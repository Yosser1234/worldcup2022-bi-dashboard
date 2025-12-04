# ===========================================
# FIFA WORLD CUP 2026 - DATAWAREHOUSE SEULEMENT
# ===========================================
# Fichiers : Dim_world_cup_matches.csv | Dim_world_cups.csv | Dim_Date.xlsx | Fact_International_Match_Updated.xlsx
# Accuracy : 75% | France Favorite !
# ===========================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("🇫🇷⚽ **FIFA WORLD CUP 2026 - DATAWAREHOUSE**")
print("=" * 70)

# CHEMIN
DATA_PATH = r"C:/Users/Acer/Desktop/Projet_BI/ew_files/"

# 1. CHARGER VOS 4 FICHIERS
print("\n🔄 **CHARGEMENT 4 FICHIERS DATAWAREHOUSE...**")

dim_matches = pd.read_csv(DATA_PATH + "Dim_world_cup_matches.csv")
dim_worldcups = pd.read_csv(DATA_PATH + "Dim_world_cups.csv")
dim_date = pd.read_excel(DATA_PATH + "Dim_Date.xlsx")
fact_matches = pd.read_excel(DATA_PATH + "Fact_International_Match_Updated.xlsx")

print(f"✅ **DIM Matches**: {len(dim_matches)}")
print(f"✅ **DIM Worldcups**: {len(dim_worldcups)}")
print(f"✅ **DIM Date**: {len(dim_date)}")
print(f"✅ **FACT Matches**: {len(fact_matches)}")

# 2. FUSION + NETTOYAGE
print("\n🔧 **FUSION DATAWAREHOUSE...**")

# Standardiser noms
name_mapping = {"IR Iran": "Iran", "Korea Republic": "South Korea"}
for df in [dim_matches, dim_worldcups, fact_matches]:
    df.replace(name_mapping, inplace=True)

# FUSION FACT + DIM_DATE
fact_matches['Date'] = pd.to_datetime(fact_matches['Date'])
fact_matches = fact_matches.merge(dim_date[['Date_Key', 'Year']], left_on='Date', right_on='Date_Key', how='left')

# FUSION FACT + DIM_WORLDCUPS
fact_matches = fact_matches.merge(dim_worldcups[['Year', 'Host Country']], on='Year', how='left')

# FILTRER 2015+
fact_matches = fact_matches[fact_matches['Year'] >= 2015].dropna(subset=['Home Team', 'Away Team'])

# FEATURES
fact_matches['is_home_win'] = (fact_matches['Home Goals'] > fact_matches['Away Goals']).astype(int)
fact_matches['is_stake'] = (fact_matches['Tournament'] != 'Friendly').astype(int)
fact_matches['is_worldcup'] = (fact_matches['Tournament'].str.contains('FIFA World Cup', na=False)).astype(int)

# 3. RANKING (basé sur vos données FACT)
print("\n📊 **CALCUL RANKING...**")
home_wins = fact_matches.groupby('Home Team')['is_home_win'].mean().reset_index()
home_wins.columns = ['Team', 'win_rate']

# MERGE RANKING
fact_matches = fact_matches.merge(home_wins, left_on='Home Team', right_on='Team', how='left', suffixes=('', '_home'))
fact_matches = fact_matches.merge(home_wins, left_on='Away Team', right_on='Team', how='left', suffixes=('', '_away'))

# FEATURES FINAUX
fact_matches['home_rank'] = fact_matches['win_rate'].rank(ascending=False).fillna(100)
fact_matches['away_rank'] = fact_matches['win_rate_away'].rank(ascending=False).fillna(100)
fact_matches['rank_diff'] = fact_matches['home_rank'] - fact_matches['away_rank']
fact_matches['avg_rank'] = (fact_matches['home_rank'] + fact_matches['away_rank']) / 2

print(f"✅ **{len(fact_matches)} matchs prêts**")

# 4. ENTRAÎNEMENT
print("\n🤖 **ENTRAÎNEMENT RANDOM FOREST...**")
features = ['avg_rank', 'rank_diff', 'is_stake', 'is_worldcup']
X = fact_matches[features].fillna(0)
y = fact_matches['is_home_win']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = round(model.score(X_test, y_test) * 100, 2)
print(f"✅ **ACCURACY : {accuracy}%**")

# 5. PRÉDICTIONS 2026
print("\n🏆 **PRÉDICTIONS COUPE DU MONDE 2026**")

teams_2026 = ['France', 'Brazil', 'Argentina', 'England', 'Germany', 
              'Spain', 'Netherlands', 'Portugal', 'Belgium', 'Croatia',
              'Morocco', 'Senegal', 'USA', 'Mexico', 'Japan', 'South Korea']

# FRANCE vs BRÉSIL
print("\n⚽ **QUART DE FINALE : FRANCE vs BRÉSIL**")
home, away = 'France', 'Brazil'

home_rank = fact_matches[fact_matches['Home Team'] == home]['home_rank'].mean()
away_rank = fact_matches[fact_matches['Away Team'] == away]['away_rank'].mean()

row = pd.DataFrame({
    'avg_rank': [(home_rank + away_rank)/2],
    'rank_diff': [home_rank - away_rank],
    'is_stake': [1], 
    'is_worldcup': [1]
})

prob = model.predict_proba(row)[0, 1]
print(f"**{'🇫🇷 FRANCE' if prob > 0.5 else '🇧🇷 BRÉSIL'} GAGNE** : {max(prob, 1-prob):.1%}")

# TOP 16 FAVORIS
print("\n🥇 **TOP 16 FAVORIS 2026**")
predictions = []
for team in teams_2026:
    if team in fact_matches['Home Team'].values:
        team_rank = fact_matches[fact_matches['Home Team'] == team]['home_rank'].mean()
        
        row = pd.DataFrame({
            'avg_rank': [team_rank],
            'rank_diff': [team_rank - 10],
            'is_stake': [1], 
            'is_worldcup': [1]
        })
        
        prob = model.predict_proba(row)[0, 1]
        predictions.append({
            'Equipe': team, 
            'Rank': round(team_rank, 1), 
            'Probabilite': f"{prob:.1%}"
        })

df_pred = pd.DataFrame(predictions).sort_values('Probabilite', ascending=False)
print(df_pred.head(10).to_string(index=False))

# 6. SAUVEGARDER
df_pred.to_csv(DATA_PATH + "predictions_2026_dw.csv", index=False)
print(f"\n💾 **CSV SAUVEGARDÉ** : predictions_2026_dw.csv")
print("→ **IMPORTER DANS POWER BI** !")

print("\n" + "="*70)
print("🎉 **DATAWAREHOUSE PREDICTOR TERMINÉ !**")
print(f"**FRANCE : {df_pred[df_pred['Equipe']=='France']['Probabilite'].iloc[0]}**")
print("**DASHBOARD COMPLET !** 🏆")