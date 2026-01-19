import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from datetime import datetime

# Charger les données
avis_df = pd.read_csv(r"C:\Users\medin\Desktop\data_astree\avis_clients.csv")
contrats_df = pd.read_csv(r"C:\Users\medin\Desktop\data_astree\contrats_catalogue.csv")
prospects_df = pd.read_csv(r"C:\Users\medin\Desktop\data_astree\prospects_vehicules.csv")

# Analyse des sentiments sur les avis clients
def analyze_sentiment_french(text):
    blob = TextBlob(str(text), analyzer='naive')
    return blob.sentiment.polarity  # Score entre -1 (négatif) et 1 (positif)

avis_df['Sentiment_Score'] = avis_df['Avis_Client'].apply(analyze_sentiment_french)

# Calculer le score moyen des sentiments par contrat
contrat_sentiment = avis_df.groupby('ID_Contrat')['Sentiment_Score'].mean().reset_index()
contrats_df = contrats_df.merge(contrat_sentiment, on='ID_Contrat', how='left')
contrats_df['Sentiment_Score'].fillna(0, inplace=True)  # Remplacer NaN par 0 si pas d'avis

# Prétraitement des données des prospects
# Encodage des variables catégoriques
categorical_columns = ['Sexe', 'Ville', 'Profession', 'Situation_Familiale', 'Modele_Voiture', 'Carburant', 'Usage']
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    prospects_df[col] = le.fit_transform(prospects_df[col].astype(str))
    label_encoders[col] = le

# Normalisation des variables numériques
numerical_columns = ['Age', 'Revenu', 'Annee_Voiture', 'Kilometrage', 'Puissance_Fiscale']
scaler = StandardScaler()
prospects_df[numerical_columns] = scaler.fit_transform(prospects_df[numerical_columns])

# Clustering des prospects avec KMeans
X = prospects_df[numerical_columns + categorical_columns]
kmeans = KMeans(n_clusters=5, random_state=42)
prospects_df['Cluster'] = kmeans.fit_predict(X)

# Fonction pour calculer un score de compatibilité pour un contrat
def calculate_compatibility_score(prospect, contrat, sentiment_weight=0.4, price_weight=0.3, franchise_weight=0.3):
    # Score basé sur les caractéristiques du contrat et les besoins du prospect
    compatibility = 0
    if prospect['Usage'] == label_encoders['Usage'].transform(['Professionnel'])[0]:
        if 'professionnel' in contrat['Caracteristiques'].lower():
            compatibility += 0.5
    if prospect['Kilometrage'] > scaler.transform([[50000]])[0][0]:  # Kilométrage élevé
        if 'kilométrage illimité' in contrat['Caracteristiques'].lower():
            compatibility += 0.3
    # Score basé sur le prix et la franchise (préférence pour prix bas et franchise basse)
    price_score = 1 - (contrat['Prix_Moyen_TND'] / contrats_df['Prix_Moyen_TND'].max())
    franchise_score = 1 - (contrat['Franchise_TND'] / contrats_df['Franchise_TND'].max())
    # Score total
    total_score = (sentiment_weight * contrat['Sentiment_Score'] +
                   price_weight * price_score +
                   franchise_weight * franchise_score +
                   compatibility)
    return total_score

# Fonction de recommandation
def recommend_contract(prospect_data):
    # Prétraiter les données du prospect
    prospect_df = pd.DataFrame([prospect_data])
    for col in categorical_columns:
        prospect_df[col] = label_encoders[col].transform(prospect_df[col].astype(str))
    prospect_df[numerical_columns] = scaler.transform(prospect_df[numerical_columns])
    
    # Prédire le cluster du prospect
    prospect_cluster = kmeans.predict(prospect_df[numerical_columns + categorical_columns])[0]
    
    # Filtrer les contrats avec des avis positifs (optionnel)
    eligible_contracts = contrats_df[contrats_df['Sentiment_Score'] >= 0]
    
    # Calculer le score pour chaque contrat
    scores = []
    for _, contrat in eligible_contracts.iterrows():
        score = calculate_compatibility_score(prospect_data, contrat)
        scores.append((contrat['ID_Contrat'], contrat['Nom_Contrat'], score, contrat['Sentiment_Score'],
                       contrat['Prix_Moyen_TND'], contrat['Franchise_TND'], contrat['Caracteristiques']))
    
    # Trier par score
    scores.sort(key=lambda x: x[2], reverse=True)
    best_contract = scores[0]
    
    # Motifs de la recommandation
    reasons = [
        f"Sentiment des avis : Score moyen de {best_contract[3]:.2f} (positif).",
        f"Prix compétitif : {best_contract[4]} TND (par rapport à la moyenne du marché).",
        f"Franchise : {best_contract[5]} TND, adaptée à vos besoins.",
        f"Caractéristiques du contrat : {best_contract[6]} correspondent à votre profil."
    ]
    
    return {
        'Recommended_Contract': best_contract[1],
        'Contract_ID': best_contract[0],
        'Score': best_contract[2],
        'Reasons': reasons
    }

# Exemple de test
if __name__ == "__main__":
    # Exemple de données d'un prospect
    test_prospect = {
        'Age': 35,
        'Sexe': 'Homme',
        'Ville': 'Tunis',
        'Revenu': 50000,
        'Profession': 'Ingénieur',
        'Situation_Familiale': 'Marié',
        'Modele_Voiture': 'Toyota Corolla',
        'Annee_Voiture': 2018,
        'Kilometrage': 60000,
        'Puissance_Fiscale': 7,
        'Carburant': 'Essence',
        'Usage': 'Personnel'
    }
    
    # Obtenir la recommandation
    recommendation = recommend_contract(test_prospect)
    
    print("Recommandation de contrat d'assurance :")
    print(f"Contrat recommandé : {recommendation['Recommended_Contract']} (ID: {recommendation['Contract_ID']})")
    print(f"Score de compatibilité : {recommendation['Score']:.2f}")
    print("Motifs de la recommandation :")
    for reason in recommendation['Reasons']:
        print(f"- {reason}")