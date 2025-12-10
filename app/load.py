from dotenv import load_dotenv
load_dotenv()

# Load function
# Save transformed data with prediction to Database

def load(df, engine):
    try:
        # Write entire Dataframe
        df.to_sql('transactions', engine, if_exists='append', index=False)
        print(f"Données enregistrées avec succès sur {engine.url.database}.transactions")
    except Exception as e:
        print(f"Erreur lors de l'enregistrement en base de données : {str(e)}")
