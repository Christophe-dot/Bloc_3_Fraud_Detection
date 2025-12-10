from dotenv import load_dotenv
load_dotenv()

import requests
import json
from datetime import datetime

# Extract function
# Connect API to get real_time (simulated) transactions
# Save raw data to S3 bucket in json

def extract(API_URL, s3_client, bucket_name):
    
    # # Load and read json
    response = requests.get(API_URL)
    if response.status_code == 200:
        data_api = json.loads(response.text)
        data_api = json.loads(data_api)
        
        # Create a unique filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        file_name = f'bloc3/raw_data/transaction_{timestamp}.json'
        
        # Convert data to JSON string
        json_data = json.dumps(data_api, ensure_ascii=False, indent=2)
        
        # Upload to S3
        try:
            s3_client.put_object(
                Bucket=bucket_name,
                Key=file_name,
                Body=json_data,
                ContentType='application/json'
            )
            print(f"Données enregistrées avec succès sur S3: s3://{bucket_name}/{file_name}")
            return data_api
        except Exception as e:
            print(f"Erreur lors de l'enregistrement sur S3: {str(e)}")
            return None
    else:
        print(f"Erreur API: status code {response.status_code}")