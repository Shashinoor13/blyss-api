import os
import pickle
import re
import warnings
from dataclasses import dataclass, field
from datetime import datetime

import joblib
import spacy
from dateutil import parser as date_parser

warnings.filterwarnings("ignore")


class IntentModelAdapter:
    """Adapter for artifacts that store vectorizer + classifier."""

    def __init__(self, vectorizer, classifier, service_names=None):
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.service_names = service_names or []

    def predict(self, texts):
        vectors = self.vectorizer.transform(texts)
        return self.classifier.predict(vectors)


@dataclass
class ConversationState:
    active_intent: str | None = None
    missing_slots: list[str] = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    awaiting_confirmation: bool = False

    def reset(self):
        self.active_intent = None
        self.missing_slots = []
        self.slots = {}
        self.awaiting_confirmation = False


class ChatBot:
    EXIT_COMMANDS = {"exit", "quit"}
    YES_SET = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "please do"}
    NO_SET = {"no", "n", "nope", "nah", "not now"}

    def __init__(self, model_filename="chatbot_model.pkl", spacy_model="en_core_web_sm"):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.state = ConversationState()

        print("Loading NLP models...")
        self.nlp = self._load_spacy(spacy_model)
        self.model = self._load_intent_model(model_filename)
        self.service_names = getattr(self.model, "service_names", [])

    def start_chat(self):
        print("\n--- Blys AI Assistant Started (Type 'exit' to quit) ---")
        while True:
            user_input = input("\nCustomer: ").strip()
            if user_input.lower() in self.EXIT_COMMANDS:
                break
            reply = self.handle_message(user_input)
            print(reply)

    def handle_message(self, user_input):
        if self.state.active_intent is None:
            return self._handle_new_intent(user_input)

        if self.state.active_intent == "reschedule" and self.state.awaiting_confirmation:
            return self._handle_reschedule_confirmation(user_input)

        self._collect_slots(user_input)
        self.state.missing_slots = self._missing_slots_for_active_intent()

        invalid_date_msg = self._enforce_reschedule_date_rule()
        if invalid_date_msg:
            return invalid_date_msg

        if not self.state.missing_slots:
            reply = self._final_response(self.state.active_intent, self.state.slots)
            self.state.reset()
            return reply

        return self._slot_prompt(self.state.missing_slots[0], self.state.active_intent)

    def _handle_new_intent(self, user_input):
        intent = self.model.predict([user_input])[0]

        if intent == "reschedule":
            self._start_flow(intent="reschedule", user_input=user_input, collect_initial=False)
            self.state.awaiting_confirmation = True
            return (
                'AI: "Yes, you can reschedule your booking through the Blys app. '
                'Would you like me to assist you?"'
            )

        if intent in {"booking", "cancellation"}:
            self._start_flow(intent=intent, user_input=user_input, collect_initial=True)

            invalid_date_msg = self._enforce_reschedule_date_rule()
            if invalid_date_msg:
                return invalid_date_msg

            if not self.state.missing_slots:
                reply = self._final_response(intent, self.state.slots)
                self.state.reset()
                return reply
            return self._slot_prompt(self.state.missing_slots[0], intent)

        if intent == "pricing":
            return (
                'AI: "Our prices vary by service and therapist availability. '
                'Tell me the service name and I can estimate the range."'
            )

        return 'AI: "I can help with booking, rescheduling, cancellation, and pricing."'

    def _handle_reschedule_confirmation(self, user_input):
        normalized = user_input.strip().lower()
        if normalized in self.YES_SET:
            self.state.awaiting_confirmation = False
            self.state.missing_slots = self._required_slots("reschedule")
            return self._slot_prompt(self.state.missing_slots[0], "reschedule")
        if normalized in self.NO_SET:
            self.state.reset()
            return 'AI: "No problem. Your booking remains unchanged. Let me know if you need anything else."'
        return 'AI: "Please reply Yes or No so I can continue with your reschedule request."'

    def _start_flow(self, intent, user_input, collect_initial):
        self.state.active_intent = intent
        self.state.slots = {}
        self.state.awaiting_confirmation = False

        if collect_initial:
            self._collect_slots(user_input)

        self.state.missing_slots = self._missing_slots_for_active_intent()

    def _missing_slots_for_active_intent(self):
        required = self._required_slots(self.state.active_intent)
        return [slot for slot in required if slot not in self.state.slots]

    @staticmethod
    def _required_slots(intent):
        if intent == "booking":
            return ["email", "service", "datetime"]
        if intent == "reschedule":
            return ["booking_id", "datetime"]
        if intent == "cancellation":
            return ["booking_id"]
        return []

    def _collect_slots(self, user_input):
        detected_datetime = self._extract_datetime(user_input)
        if detected_datetime:
            self.state.slots["datetime"] = detected_datetime

        if self.state.active_intent == "booking":
            detected_email = self._extract_email(user_input)
            if detected_email:
                self.state.slots["email"] = detected_email

            detected_service = self._extract_service(user_input)
            if detected_service:
                self.state.slots["service"] = detected_service

        if self.state.active_intent in {"reschedule", "cancellation"}:
            detected_booking_id = self._extract_booking_id(user_input)
            if detected_booking_id:
                self.state.slots["booking_id"] = detected_booking_id

    @staticmethod
    def _slot_prompt(slot_name, intent):
        if slot_name == "email":
            return 'AI: "Sure, I can help with that. What is your email address?"'
        if slot_name == "service":
            return 'AI: "Which service would you like to book?"'
        if slot_name == "datetime" and intent == "booking":
            return 'AI: "What date and time would you like for this booking?"'
        if slot_name == "booking_id" and intent == "reschedule":
            return (
                'AI: "Please share your booking ID so I can help reschedule '
                '(e.g., BK-20250315-001)."'
            )
        if slot_name == "booking_id" and intent == "cancellation":
            return (
                'AI: "Please share your booking ID so I can cancel it '
                '(e.g., BK-20250315-001)."'
            )
        if slot_name == "datetime" and intent == "reschedule":
            return 'AI: "What new date and time would you like instead?"'
        return 'AI: "Could you share a bit more detail?"'

    @staticmethod
    def _final_response(intent, slots):
        if intent == "booking":
            return (
                f'AI: "Your {slots["service"]} booking for {slots["datetime"]} has been submitted. '
                f'A confirmation will be sent to {slots["email"]}."'
            )
        if intent == "reschedule":
            return (
                f'AI: "Got it. I have submitted a reschedule request for booking '
                f'{slots["booking_id"]} to {slots["datetime"]}. You will be notified once confirmed."'
            )
        if intent == "cancellation":
            return (
                f'AI: "Your cancellation request for booking {slots["booking_id"]} has been submitted. '
                'You will receive a confirmation shortly."'
            )
        return 'AI: "Done."'

    def _enforce_reschedule_date_rule(self):
        if self.state.active_intent != "reschedule":
            return None

        date_text = self.state.slots.get("datetime")
        if not date_text:
            return None

        if self._is_past_date_text(date_text):
            del self.state.slots["datetime"]
            self.state.missing_slots = self._missing_slots_for_active_intent()
            return (
                'AI: "I can only reschedule to today or a future date. '
                'Please share a new date and time."'
            )
        return None

    @staticmethod
    def _is_past_date_text(datetime_text):
        lower = datetime_text.lower()
        if any(token in lower for token in ["yesterday", "ago", "last ", "previous "]):
            return True
        if "today" in lower or "tomorrow" in lower:
            return False

        try:
            parsed = date_parser.parse(datetime_text, fuzzy=True)
        except Exception:
            return False

        return parsed.date() < datetime.now().date()

    def _extract_datetime(self, text):
        doc = self.nlp(text)
        datetime_entities = [ent.text for ent in doc.ents if ent.label_ in {"DATE", "TIME"}]
        return " ".join(datetime_entities) if datetime_entities else None

    @staticmethod
    def _extract_booking_id(text):
        match = re.search(r"\b([A-Z]{2,4}-?\d{6,10}-?\d{2,5})\b", text, flags=re.IGNORECASE)
        return match.group(1).upper() if match else None

    @staticmethod
    def _extract_email(text):
        match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
        return match.group(0).lower() if match else None

    def _extract_service(self, text):
        text_lower = text.lower()
        for service in sorted(self.service_names, key=len, reverse=True):
            if service.lower() in text_lower:
                return service
        return None

    def _load_spacy(self, model_name):
        try:
            return spacy.load(model_name)
        except OSError:
            print("Downloading spaCy model...")
            from spacy.cli import download

            download(model_name)
            return spacy.load(model_name)

    def _load_intent_model(self, filename):
        candidate_paths = self._candidate_model_paths(filename)
        existing_paths = [path for path in candidate_paths if os.path.exists(path)]
        if not existing_paths:
            raise FileNotFoundError(
                f"Could not find model file '{filename}'. Checked: {candidate_paths}"
            )

        model_path = existing_paths[0]
        try:
            with open(model_path, "rb") as f:
                loaded = pickle.load(f)
        except Exception:
            loaded = joblib.load(model_path)

        if isinstance(loaded, dict):
            if "vectorizer" in loaded and "intent_classifier" in loaded:
                return IntentModelAdapter(
                    vectorizer=loaded["vectorizer"],
                    classifier=loaded["intent_classifier"],
                    service_names=loaded.get("service_names", []),
                )
            raise ValueError(
                "Model artifact dictionary is missing required keys: "
                "'vectorizer' and 'intent_classifier'."
            )

        if hasattr(loaded, "predict"):
            return loaded

        raise ValueError("Loaded model object does not implement a 'predict' method.")

    def _candidate_model_paths(self, filename):
        if os.path.isabs(filename):
            return [filename]
        return [
            filename,
            os.path.join(self.base_dir, filename),
            os.path.join(self.base_dir, "outputs", "models", filename),
            os.path.join(self.base_dir, "outputs", "models", os.path.basename(filename)),
        ]


if __name__ == "__main__":
    bot = ChatBot()
    bot.start_chat()
