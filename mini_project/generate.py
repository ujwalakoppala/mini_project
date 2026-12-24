
import pandas as pd
from pathlib import Path

# Create 100 synthetic hotel reviews

reviews = [
    "The room was dirty and housekeeping did not clean it properly.",
    "The reception staff was rude and check-in took too long.",
    "The food was cold and breakfast quality was poor.",
    "The air conditioner was not working and the room was too hot.",
    "I was charged twice for the same booking.",
    "The bathroom was not cleaned and towels were missing.",
    "The front desk staff was helpful and check-in was smooth.",
    "Excellent food and friendly restaurant staff.",
    "The room was clean and comfortable. Great experience.",
    "The hotel was wonderful and everything was perfect.",
    "The WiFi was not working and the television was broken.",
    "The bill included extra charges that were not explained.",
    "Room service was delayed and the staff was unhelpful.",
    "The bed sheets were dirty and the bathroom had a bad smell.",
    "The receptionist was helpful but the check-in process was slow.",
    "The dinner was tasteless and the food arrived cold.",
    "The shower was leaking and the bathroom tap was broken.",
    "I had a billing issue and the refund was not processed.",
    "The housekeeping team ignored my cleaning request.",
    "The staff was polite and the hotel was very comfortable.",
    "The room was dirty, food was cold, AC was broken, staff was rude, and I was overcharged.",
    "Breakfast was delicious and the room was excellent.",
    "The lift was not working properly and maintenance was poor.",
    "The receptionist gave incorrect information about my booking.",
    "The room service was excellent and the staff was friendly."
]

branches = ["Hyderabad", "Bangalore", "Chennai", "Mumbai", "Delhi"]

months = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

ratings = [1, 2, 3, 4, 5]

data = []

for i in range(100):
    review_text = reviews[i % len(reviews)]

    # Assign ratings based on review sentiment
    if i % len(reviews) in [6, 7, 8, 9, 19, 21, 24]:
        rating = 5
    elif i % len(reviews) in [0, 1, 2, 3, 4, 10, 11, 12, 13, 15, 16, 17, 20, 22]:
        rating = 1
    else:
        rating = 3

    data.append({
        "review_id": f"REV{i + 1:03d}",
        "hotel_branch": branches[i % len(branches)],
        "stay_month": months[i % len(months)],
        "rating": rating,
        "review_text": review_text
    })

# Convert data into a DataFrame
df = pd.DataFrame(data)

# Create data folder if it does not exist
data_folder = Path("data")
data_folder.mkdir(exist_ok=True)

# Save CSV file
file_path = data_folder / "hotel_reviews.csv"
df.to_csv(file_path, index=False)

print("Hotel reviews dataset generated successfully!")
print(f"Total records: {len(df)}")
print(f"Saved location: {file_path}")
print("\nDataset preview:")
print(df.head())
