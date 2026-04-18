# Retail Data AI Dashboard

This is a Dash-based AI dashboard for analyzing retail transaction data. It uses LangChain and Groq (LLaMA 3) to provide natural language insights and automated visualizations.

## Features
- **Data Upload**: Upload CSV or Excel files.
- **AI Insights**: Ask questions about your data in plain English.
- **Automated Visualization**: Describe the plot you want, and the AI generates it using Plotly Express.
- **Interactive Grid**: View and filter your data with Ag-Grid.

## Local Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file and add your Groq API Key:
   ```
   GROQ_API_KEY=your_api_key_here
   ```
4. Run the app:
   ```bash
   python app.py
   ```

## Deployment

### GitHub
1. Create a new repository on GitHub.
2. Run the following commands:
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git branch -M main
   git push -u origin main
   ```

### Hugging Face Spaces
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space).
2. For "SDK", select **Docker**.
3. Choose the "Blank" template.
4. Push your code to the Hugging Face Space repository.
5. **Important**: Go to the Space "Settings" and add a Secret named `GROQ_API_KEY` with your actual key.

---
Powered by LangChain, Plotly, Dash, and Groq.
