# GHOST - Finance Tracker Project

This project is a personal finance assistant that provides insights on spending patterns, categorizes transactions, and detects potential fraud—all while running locally to ensure data privacy.

## Project Structure
- `app.py`: The Streamlit front-end for user interaction.
- `api.py`: The Flask back-end API that serves the AI models.
- `model_trainer.py`: A script to train and save the AI models.
- `requirements.txt`: A list of all necessary Python libraries.

## 🚀 How to Run

Follow these steps to get the application running.

### Step 1: Install Dependencies
Open your terminal and run the following command to install all required libraries:
```bash
pip install -r requirements.txt
```

### Step 2: Train the AI Models
Before starting the application, you need to train the models. Run this command once:
```bash
python model_trainer.py
```
This will create two files: `category_model.joblib` and `fraud_model.joblib`.

### Step 3: Start the Flask API Backend
Open a **new terminal window** and run the following command. Keep this terminal running.
```bash
python api.py
```
You should see output indicating that the Flask server is running on port 5000.

### Step 4: Run the Streamlit App Frontend
Open a **third terminal window** and run the following command:
```bash
streamlit run app.py
```
Your web browser should automatically open with the GHOST application running. You can now upload a transaction file to begin.