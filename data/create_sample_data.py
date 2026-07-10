import pandas as pd

data = {
    "label": ["ham","spam","ham","spam","ham","spam","ham","spam","ham","spam"],
    "text": [
        "Hey, are we still meeting for lunch tomorrow?",
        "WINNER!! You have won a free iPhone, click here to claim now!!!",
        "Please find attached the report for this week.",
        "URGENT: Your account has been suspended, verify immediately at this link.",
        "Can you send me the meeting notes from yesterday?",
        "Congratulations! You've been selected for a $5000 cash prize, claim now.",
        "Let's catch up this weekend, call me when free.",
        "Get rich quick! Invest now and double your money in 24 hours.",
        "The project deadline has been moved to next Friday.",
        "You have won a lottery worth $1,000,000. Send your bank details to claim."
    ]
}

df = pd.DataFrame(data)
df.to_csv("emails.csv", index=False)
print("Sample emails.csv created")