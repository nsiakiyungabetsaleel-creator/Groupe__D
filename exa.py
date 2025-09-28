import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# 1. Génération des données de démonstration avec de nouvelles variables
np.random.seed(42)

n_samples = 500
age = np.random.randint(18, 65, size=n_samples)
bmi = np.random.uniform(20, 40, size=n_samples)
children = np.random.randint(0, 6, size=n_samples)
smoker = np.random.choice(['yes', 'no'], size=n_samples, p=[0.2, 0.8])
region = np.random.choice(['northeast', 'southeast', 'southwest', 'northwest'], size=n_samples)
sexe = np.random.choice(['f', 'm'], size=n_samples)


# Création d'une formule pour les charges médicales (plus réaliste)
charges = (200 * age + 150 * bmi + 500 * children + 25000 * (smoker == 'yes') +
           5000 * (region == 'southeast')- 1000 * (sexe=='f') +  np.random.normal(0, 5000, size=n_samples))

data = {'age': age, 'bmi': bmi, 'children': children, 'smoker': smoker, 'region': region,'sexe':sexe, 'charges': charges}
df = pd.DataFrame(data)

print("Aperçu du jeu de données avec toutes les variables :")
print(df.head())
print("-" * 30)

# 2. Préparation des données avec encodage
# Définir les variables numériques et catégorielles
categorical_features = ['smoker', 'region','sexe']
numerical_features = ['age', 'bmi', 'children']
X = df[numerical_features + categorical_features]
y = df['charges']

# Utilisation de ColumnTransformer pour l'encodage One-Hot

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(), categorical_features)],
    remainder='passthrough')

X_encoded = preprocessor.fit_transform(X)

# Séparation des données

X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# 3. Modélisation

models = {
    "Régression Linéaire": LinearRegression(),
    "Random Forest Regressor": 

RandomForestRegressor(random_state=42),
    "Régression Ridge": Ridge(alpha=1.0)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {"RMSE": rmse, "MAE": mae, "R² Score": r2}

results_df = pd.DataFrame(results).T
print("Performances des modèles (avec toutes les variables) :")
print(results_df)

# 4. Visualisation des résultats du meilleur modèle (Random Forest dans ce cas)
best_model = RandomForestRegressor(random_state=42)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred_best)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Prédictions vs Valeurs Réelles (Random Forest Regressor)')
plt.xlabel('Charges Médicales Réelles')
plt.ylabel('Charges Médicales Prédites')
plt.show()

# Assurez-vous d'avoir les données 'df' chargées et prêtes

# --- Variables numériques ---

print("Visualisation des distributions des variables numériques...")

plt.figure(figsize=(15, 10))

# Histogramme pour l'âge
plt.subplot(2, 2, 1)
sns.histplot(df['age'], kde=True)
plt.title('Distribution de l\'Âge')

# Histogramme pour l'IMC
plt.subplot(2, 2, 2)
sns.histplot(df['bmi'], kde=True)
plt.title('Distribution de l\'IMC')

# Histogramme pour le nombre d'enfants

plt.subplot(2, 2, 3)
sns.histplot(df['children'], kde=False)
plt.title('Distribution du nombre d\'enfants')

# Histogramme pour les charges médicales
plt.subplot(2, 2, 4)
sns.histplot(df['charges'], kde=True)
plt.title('Distribution des Charges Médicales')

plt.tight_layout()
plt.show()

# --- Variables catégorielles ---

print("\nVisualisation des distributions des variables catégorielles...")

plt.figure(figsize=(15, 5))

# Graphique de barres pour le sexe
plt.subplot(1, 3, 1)
sns.countplot(x='sexe', data=df)
plt.title('Distribution par Sexe')

# Graphique de barres pour le statut de fumeur
plt.subplot(1, 3, 2)
sns.countplot(x='smoker', data=df)
plt.title('Distribution des Fumeurs')

# Graphique de barres pour la région
plt.subplot(1, 3, 3)
sns.countplot(x='region', data=df)
plt.title('Distribution par Région')

plt.tight_layout()
plt.show()

# 5. Interprétation des coefficients pour la régression linéaire (encodage à considérer)
print("-" * 30)
if "Régression Linéaire" in models:
    lin_reg_model = models["Régression Linéaire"]
    feature_names = preprocessor.get_feature_names_out()
    print("Interprétation des coefficients du modèle de Régression Linéaire :")
    for feature, coef in zip(feature_names, lin_reg_model.coef_):
        print(f"Poids de {feature}: {coef:.2f}")

       

# Boxplot des charges par région
plt.figure(figsize=(8, 5))
sns.boxplot(x='region', y='charges', data=df, palette='Set2')
plt.title("charges par region")
plt.xlabel("region")
plt.ylabel("charges")
plt.show()
