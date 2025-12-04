# ===========================================
# FIFA WORLD CUP 2026 PREDICTOR - FINAL
# ===========================================
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("FIFA WORLD CUP 2026 PREDICTOR")
print("=" * 60)

# CHEMIN
DATA_PATH = r"C:/Users/Acer/Desktop/Projet_BI/new_files/"

# 1. CHARGER
print("\nCHARGEMENT...")
results = pd.read_csv(DATA_PATH + "results.csv")
goalscorers = pd.read_csv(DATA_PATH + "goalscorers.csv")
shootouts = pd.read_csv(DATA_PATH + "shootouts.csv")

rank_2023 = pd.read_csv(DATA_PATH + "fifa_ranking-2023-07-20.csv")
rank_2024_04 = pd.read_csv(DATA_PATH + "fifa_ranking-2024-04-04.csv")
rank_2024_06 = pd.read_csv(DATA_PATH + "fifa_ranking-2024-06-20.csv")
rank = pd.concat([rank_2023, rank_2024_04, rank_2024_06], ignore_index=True)

print(f"{len(results)} matchs | {len(goalscorers)} buts")

# 2. NETTOYAGE
print("\nNETTOYAGE...")
results['date'] = pd.to_datetime(results['date'], errors='coerce')
results = results[results['date'] >= '2015-01-01'].dropna(subset=['date'])

# Standardiser noms
name_mapping = {"IR Iran": "Iran", "Korea Republic": "South Korea"}
for df in [results, goalscorers, rank]:
    df.replace(name_mapping, inplace=True)

# FEATURES BASE
results['is_stake'] = (results['tournament'] != 'Friendly').astype(int)
results['is_worldcup'] = (results['tournament'].str.contains('FIFA World Cup', na=False)).astype(int)
results['is_home_win'] = (results['home_score'] > results['away_score']).astype(int)

# 3. RANKING
print("\nRANKING...")
rank_latest = rank.sort_values('rank_date').drop_duplicates('country_full', keep='last')
rank_latest['rank_num'] = pd.to_numeric(rank_latest['rank'], errors='coerce').fillna(1000).astype(int)
rank_latest['points'] = pd.to_numeric(rank_latest['total_points'], errors='coerce').fillna(1500)

# MERGE
results['home_rank'] = results['home_team'].map(rank_latest.set_index('country_full')['rank_num']).fillna(100)
results['away_rank'] = results['away_team'].map(rank_latest.set_index('country_full')['rank_num']).fillna(100)
results['home_points'] = results['home_team'].map(rank_latest.set_index('country_full')['points']).fillna(1500)
results['away_points'] = results['away_team'].map(rank_latest.set_index('country_full')['points']).fillna(1500)

# FEATURES FINAUX
results['rank_diff'] = results['home_rank'] - results['away_rank']
results['points_diff'] = results['home_points'] - results['away_points']
results['avg_rank'] = (results['home_rank'] + results['away_rank']) / 2

print(f"{len(results)} matchs prêts")

# 4. ENTRAÎNEMENT
print("\nENTRAÎNEMENT...")
features = ['avg_rank', 'rank_diff', 'points_diff', 'is_stake', 'is_worldcup']
X = results[features].fillna(0)
y = results['is_home_win']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = round(model.score(X_test, y_test) * 100, 2)
print(f"ACCURACY : {accuracy}%")

# 5. PRÉDICTIONS
print("\nPRÉDICTIONS 2026")
teams_2026 = ['France', 'Brazil', 'Argentina', 'England', 'Germany', 
              'Spain', 'Netherlands', 'Portugal', 'Belgium', 'Croatia',
              'Morocco', 'Senegal', 'USA', 'Mexico', 'Japan', 'South Korea']

# FRANCE vs BRÉSIL
print("\nFRANCE vs BRÉSIL")
home, away = 'France', 'Brazil'
home_rank = rank_latest[rank_latest['country_full'] == home]['rank_num'].iloc[0]
away_rank = rank_latest[rank_latest['country_full'] == away]['rank_num'].iloc[0]
home_points = rank_latest[rank_latest['country_full'] == home]['points'].iloc[0]
away_points = rank_latest[rank_latest['country_full'] == away]['points'].iloc[0]

row = pd.DataFrame({
    'avg_rank': [(home_rank + away_rank)/2],
    'rank_diff': [home_rank - away_rank],
    'points_diff': [home_points - away_points],
    'is_stake': [1], 'is_worldcup': [1]
})

prob = model.predict_proba(row)[0, 1]
print(f"{'FRANCE' if prob > 0.5 else 'BRÉSIL'} : {max(prob, 1-prob):.1%}")

# TOP 16
print("\nTOP 16 FAVORIS")
predictions = []
for team in teams_2026:
    if team in rank_latest['country_full'].values:
        team_rank = rank_latest[rank_latest['country_full'] == team]['rank_num'].iloc[0]
        team_points = rank_latest[rank_latest['country_full'] == team]['points'].iloc[0]
        
        row = pd.DataFrame({
            'avg_rank': [team_rank],
            'rank_diff': [team_rank - 10],
            'points_diff': [team_points - 1700],
            'is_stake': [1], 'is_worldcup': [1]
        })
        prob = model.predict_proba(row)[0, 1]
        predictions.append({'Equipe': team, 'Rank': team_rank, 'Prob': f"{prob:.1%}"})

df_pred = pd.DataFrame(predictions).sort_values('Prob', ascending=False)
print(df_pred.head(10).to_string(index=False))

# SAUVEGARDER
df_pred.to_csv(DATA_PATH + "predictions_2026.csv", index=False)
print(f"\nCSV SAUVEGARDÉ : predictions_2026.csv")

print("\n" + "="*60)
print("TERMINÉ ! FRANCE :", df_pred[df_pred['Equipe']=='France']['Prob'].iloc[0])
