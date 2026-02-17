import pandas as pd
import random
from datetime import datetime, timedelta

# Helper functions to generate random data
def random_date(start_date, end_date):
    return start_date + timedelta(days=random.randint(0, (end_date - start_date).days))

def random_loan_purpose():
    return random.choice(['education', 'personal', 'medical', 'travel'])

def random_loan_amount():
    return random.choice([20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000])

def random_approval():
    return random.choice([0, 1])

def random_high_risk():
    return random.choice([0, 1])

# Generate data for applications.csv
def generate_applications(num_rows=1000):
    applicants = [f"A{str(i).zfill(3)}" for i in range(1, num_rows + 1)]
    applications = []
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 2, 28)

    for applicant_id in applicants:
        num_applications = random.randint(1, 3)  # An applicant can apply for multiple loans
        for _ in range(num_applications):
            application_date = random_date(start_date, end_date).strftime('%Y-%m-%d')
            loan_amount = random_loan_amount()
            loan_purpose = random_loan_purpose()
            approved = random_approval()
            applications.append([applicant_id, application_date, loan_amount, loan_purpose, approved])

    applications_df = pd.DataFrame(applications, columns=["applicant_id", "application_date", "loan_amount", "loan_purpose", "approved"])
    return applications_df

# Generate data for labels.csv (high_risk/low_risk)
def generate_labels(applicants, num_rows=1000):
    labels = []
    for applicant_id in applicants:
        high_risk = random_high_risk()
        labels.append([applicant_id, high_risk])

    labels_df = pd.DataFrame(labels, columns=["applicant_id", "high_risk"])
    return labels_df

# Generate data for live_applications.csv
def generate_live_applications(num_rows=1000):
    applicants = [f"A{str(i).zfill(3)}" for i in range(1, num_rows + 1)]
    live_applications = []
    start_date = datetime(2026, 2, 1)
    end_date = datetime(2026, 2, 28)

    for applicant_id in applicants:
        num_applications = random.randint(1, 3)  # An applicant can apply for multiple loans
        for _ in range(num_applications):
            application_date = random_date(start_date, end_date).strftime('%Y-%m-%d')
            loan_amount = random_loan_amount() + random.randint(10000, 50000)  # Higher loan amounts for live data
            loan_purpose = random_loan_purpose()
            approved = random_approval()
            live_applications.append([applicant_id, application_date, loan_amount, loan_purpose, approved])

    live_applications_df = pd.DataFrame(live_applications, columns=["applicant_id", "application_date", "loan_amount", "loan_purpose", "approved"])
    return live_applications_df

# Generate and save the datasets
applications_df = generate_applications(1000)
applications_df.to_csv('data/applications.csv', index=False)

applicants = applications_df['applicant_id'].unique()
labels_df = generate_labels(applicants, 1000)
labels_df.to_csv('data/labels.csv', index=False)

live_applications_df = generate_live_applications(1000)
live_applications_df.to_csv('data/live_applications.csv', index=False)

print("Data generation completed and saved to CSV files.")
