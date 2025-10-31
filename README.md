# AI Credit Scoring Dashboard

A Streamlit web application for AI-based credit scoring with interactive dashboard and machine learning capabilities.

## Features

- **Interactive Dashboard**: Real-time credit scoring for users
- **Machine Learning**: Train custom models on uploaded CSV data
- **Risk Assessment**: Visual gauge charts and risk analysis
- **Transaction Management**: Add transactions dynamically
- **Batch Processing**: Upload CSV files for bulk scoring
- **Data Visualization**: Plotly charts and tables

## Live Demo

🚀 **[View Live App](https://your-app-name.streamlit.app)** *(will be available after deployment)*

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-username/credit-scoring-app.git
cd credit-scoring-app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the app:
```bash
streamlit run credit_scoring_dashboard.py
```

## Usage

1. **Select User**: Choose between Alice or Bob to view their credit profiles
2. **View Metrics**: See credit score, risk level, and loan eligibility
3. **Add Transactions**: Use the expander to add new transactions and see real-time score updates
4. **Upload Data**: Use the sidebar to upload CSV files for batch training and scoring
5. **Enable ML Training**: Check the box to train a Random Forest model on your data

## Architecture

The app follows a clean OOP design with these core classes:
- `User`: Manages user data and transaction history
- `Transaction`: Represents individual transactions
- `DataAnalyzer`: Normalizes and extracts features from transaction data
- `MLModel`: Handles machine learning training and predictions
- `CreditScoring`: Generates credit scores and risk assessments
- `LoanService`: Manages loan eligibility decisions

## CSV Format for Upload

Your CSV should contain these columns:
- `user_id`: Unique user identifier
- `amount`: Transaction amount
- `high_value`: Boolean indicating high-value transactions
- `target`: Risk label ('Low-risk' or 'High-risk')

## Technology Stack

- **Frontend**: Streamlit
- **ML/Data**: scikit-learn, pandas, numpy
- **Visualization**: Plotly
- **Deployment**: Streamlit Community Cloud

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - feel free to use this project for your own applications.
