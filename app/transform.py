from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import mlflow
from sqlalchemy import create_engine
from datetime import datetime

#Transform function

def transform(data_api, s3_client, bucket_name):

    # Set model (artifact MLFlow)
    logged_model = 'runs:/cdeed0fa5b1a4eea91637b24214bab34/fraud_detector_RFC'
    loaded_model = mlflow.pyfunc.load_model(logged_model)
    
    # Convert to Dataframe
    data_api_transaction = data_api['data']
    data_api_columns = data_api['columns']
    df = pd.DataFrame(data_api_transaction, columns=data_api_columns)
 
   # Preprocess data as expected by the model
    df['unix_time'] = df['current_time']/1000
    df['trans_date_trans_time'] = pd.to_datetime(df['current_time'], unit='ms').dt.strftime('%Y-%m-%d %H:%M:%S')
    df.drop(columns=['current_time'], inplace=True)
    df = df.astype({col: "float64" for col in df.select_dtypes(include=["int"]).columns})
    data_transformed = df.drop(columns=['is_fraud'])

    # Launch of the detection model (resut within a dataframe)
    classification = loaded_model.predict(pd.DataFrame(data_transformed))
    if (classification[0] == 1):
        print("************** Fraud detected! *****************")
        print("**** Mail sent to mister.blabla@gmail.com ******")
        
    # Add prediction to DataFrame
    df['classification'] = classification

    # Save transaction with classification to csv file    
    # Create filename identified with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    file_name = f'bloc3/transformed_data/transaction_{timestamp}.csv'
    
    # Convert data to CSV string
    csv_data = df.to_csv(index=False)
    
    # Upload to S3
    try:
        s3_client.put_object(
            Bucket=bucket_name,
            Key=file_name,
            Body=csv_data,
            ContentType='application/csv'
        )
        print(f"Données enregistrées avec succès sur S3: s3://{bucket_name}/{file_name}")
        return df
    except Exception as e:
        print(f"Erreur lors de l'enregistrement sur S3: {str(e)}")
