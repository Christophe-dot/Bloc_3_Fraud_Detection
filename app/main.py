from dotenv import load_dotenv
load_dotenv()

import mlflow
from sqlalchemy import create_engine
import os
import boto3
from extract import extract
from transform import transform
from load import load

if __name__ == "__main__":

    # Set tracking URI 
    mlflow.set_tracking_uri("http://localhost:4000/")

    # Set NEON DB connection string
    connection_string = os.getenv("BACKEND_STORE_URI")
    engine = create_engine(connection_string)

    # Set API URL
    API_URL = "https://sdacelo-real-time-fraud-detection.hf.space/current-transactions"

    # Set s3_client
    s3_client = boto3.client('s3')
    # Set bucket name
    bucket_name = 'bucket-laposte-christophe'

    #for i in range(200):
    while True:
        print("🛠️  EXTRACT : Calling real-time API to get transactions...")
        data_api = extract(API_URL, s3_client, bucket_name)

        if data_api:
            print("🔄 TRANSFORM : Processing transactions data...")
            df = transform(data_api, s3_client, bucket_name)

            # Save transaction with prediction to database
            print("🚀 LOAD : Saving transactions to Database...")
            load(df, engine)
            wait_time = 10
        else :
            print(f"❌ An error occurred")
            wait_time = 30
    
        print(f"⚠️  Waiting for {wait_time} seconds before next transaction...\n")
        import time
        time.sleep(wait_time)

