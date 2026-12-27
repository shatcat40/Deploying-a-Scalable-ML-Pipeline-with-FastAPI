import requests


# Define the local API URL
BASE_URL = "http://127.0.0.1:8000"

# Send a GET request to the root endpoint
response = requests.get(f"{BASE_URL}/", timeout=10)

print("GET Request")
print(f"Status Code: {response.status_code}")
response.raise_for_status()
print(f"Result: {response.json()['message']}")

# Define sample Census data
data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

# Send a POST request to generate a prediction
response = requests.post(
    f"{BASE_URL}/data/",
    json=data,
    timeout=10
)

print("\nPOST Request")
print(f"Status Code: {response.status_code}")
response.raise_for_status()
print(f"Result: {response.json()['result']}")
