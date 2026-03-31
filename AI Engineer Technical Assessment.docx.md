**Overview**

* **Duration:** 4–6 hours  
* **Submission Format:** GitHub repository (Jupyter Notebooks, Python scripts, API code)  
* **Required Skills:** Python, Machine Learning, NLP, Data Processing, AI Automation, REST API Development

 **Section 1: Customer Behavior Analysis & AI-driven Insights**

 **Task:** Given a dataset of customer interactions with Blys' platform, analyze patterns and provide insights into customer behavior.

**Dataset Example (`customer_data.csv`):** candidates can generate dataset based on following example.

| Customer\_ID | Booking\_Frequency | Avg\_Spending | Preferred\_Service | Review\_Text | Last\_Activity |
| ----- | ----- | ----- | ----- | ----- | ----- |
| 1001 | 5 | 150 | "Massage" | "Loved it\!" | 2024-03-01 |
| 1002 | 2 | 80 | "Facial" | "Too expensive" | 2024-02-20 |
| 1003 | 8 | 300 | "Wellness Package" | "Highly recommend" | 2024-02-15 |

**Deliverables:**

1. **Data Preprocessing:** Handle missing values, normalize numerical features, and extract useful information from `Review_Text` using NLP techniques (e.g., sentiment analysis).  
2. **Customer Segmentation:** Use **K-Means Clustering** or another algorithm to group customers based on behavior patterns.  
3. **Insights & Recommendations:**  
   * Identify high-value customers and suggest retention strategies.  
   * Detect customers at risk of churn and recommend engagement tactics.  
4. **Output:** A summary report (`customer_analysis.pdf` or `customer_analysis.md`).

**Section 2: AI-powered Personalization Model**

 **Task:** Train a **recommendation model** that suggests services based on past customer behavior and preferences.

**Steps to Follow:**

1. **Prepare the Data:** Convert categorical features (`Preferred_Service`) into numerical embeddings.  
2. **Train a Machine Learning Model:**  
   * **Collaborative Filtering** (Matrix Factorization) or  
   * **Content-Based Recommendation Model**  
3. **Evaluate the Model:** Use precision, recall, and mean squared error (MSE).  
4. **Save the trained model** as `recommendation_model.pkl`.

**Section 3: AI Automation – NLP Chatbot for Customer Queries and Actions**

**Task:** Implement a **basic AI chatbot** that can understand and respond to customer queries related to **booking, cancellation, and pricing**. Also **AI** should be able to take action on behalf of client according to the requests, for ex. **reschedule booking** at given date and time.

**Requirements:**

1. **Use NLP (spaCy, BERT, or OpenAI API)** to process customer queries.
2. **Example Queries & Expected Responses:**  
   * **Customer:** *"Can I reschedule my booking?"*  
   * **AI:** *"Yes, you can reschedule your booking through the Blys app. Would you like me to assist you?"*  
   * ***Customer:** “Yes”*  
   * **AI:** “Please provide the new date that you would like to reschedule your booking at”  
   * **Customer:** 30 Mar 2025 10 am  
   * **AI:** “Sent reschedule information to pro, you will get notified once its confirmed”   
3. **Train an intent classification model** for query understanding.  
4. **Save chatbot model as `chatbot_model.pkl`.**

**Section 4: AI-powered API Development**

**Task:** Build a **FastAPI or Flask REST API** that serves both:

* The **recommendation model** (`/recommend` endpoint)  
* The **NLP chatbot** (`/chatbot` endpoint)

**API Endpoints:**

1. **`POST /recommend`**

   * **Input:** Customer ID  
   * **Output:** List of recommended services  
2. **`POST /chatbot`**

   * **Input:** User query  
   * **Output:** AI-generated response

**Deliverables:**

* **`api.py`** – Python script for API  
* **`requirements.txt`** – List of dependencies

**Bonus (Optional): AI Model Deployment**

**Task:** Deploy the API using **Render, Hugging Face Spaces, or AWS Lambda**.

**Bonus Deliverables:**

* **Dockerfile** (for containerization)  
* **Live API URL**

**Submission Guidelines**

* Submit your work via a **GitHub repository** containing:  
  * `notebook.ipynb` (for customer behavior analysis, recommendation model, and chatbot)  
  * `api.py` (for serving models via REST API)  
  * `requirements.txt` (for dependencies)  
  * `README.md` (with setup and execution instructions)