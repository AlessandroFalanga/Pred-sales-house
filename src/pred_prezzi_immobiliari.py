# pred_prezzi_immobiliari_completo.py
# -*- coding: utf-8 -*-

"""
SCRIPT PER PREDIZIONE PREZZI IMMOBILIARI
Versione completa con commenti dettagliati per ogni comando
Autore: Assistente Python ML
Obiettivo: Prevedere il prezzo di immobili usando Machine Learning
Ambiente: Script Python standard (non Jupyter)
"""

# ============================================
# SEZIONE 1: IMPORT DELLE LIBRERIE NECESSARIE
# ============================================

# numpy: libreria fondamentale per calcoli numerici e operazioni matematiche
#        usata per array multidimensionali e funzioni matematiche
import numpy as np

# pandas: libreria per manipolazione e analisi dati
#         fornisce strutture dati come DataFrame (tabelle) e Serie
import pandas as pd

# matplotlib.pyplot: libreria per creare grafici e visualizzazioni
#                   'plt' è la convenzione standard per l'alias
import matplotlib.pyplot as plt

# seaborn: libreria basata su matplotlib per grafici statistici più eleganti
#          migliora l'aspetto dei grafici e semplifica la creazione di visualizzazioni complesse
import seaborn as sns

# sklearn.model_selection: moduli per la selezione e validazione dei modelli
# train_test_split: divide i dati in training set e test set
# cross_val_score: esegue validazione incrociata per valutare il modello
# GridSearchCV: cerca i migliori iperparametri per un modello
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

# sklearn.preprocessing: moduli per il preprocessing dei dati
# StandardScaler: standardizza le features (media=0, deviazione standard=1)
# OneHotEncoder: trasforma variabili categoriche in variabili binarie (0/1)
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# sklearn.impute: moduli per gestire valori mancanti nei dati
# SimpleImputer: sostituisce i valori NaN con valori statistici (media, mediana, moda)
from sklearn.impute import SimpleImputer

# sklearn.compose: moduli per combinare trasformazioni
# ColumnTransformer: applica trasformazioni diverse a colonne diverse del DataFrame
from sklearn.compose import ColumnTransformer

# sklearn.pipeline: moduli per creare pipeline di elaborazione
# Pipeline: sequenzializza più passi di preprocessing e modeling
from sklearn.pipeline import Pipeline

# sklearn.ensemble: moduli per algoritmi ensemble (combinazione di più modelli)
# RandomForestRegressor: ensemble di alberi decisionali per regressione
# GradientBoostingRegressor: algoritmo boosting sequenziale per regressione
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# sklearn.linear_model: moduli per modelli lineari
# Ridge: regressione lineare con regolarizzazione L2 (riduce overfitting)
# Lasso: regressione lineare con regolarizzazione L1 (seleziona features importanti)
from sklearn.linear_model import Ridge, Lasso

# sklearn.metrics: moduli per metriche di valutazione
# mean_squared_error: calcola l'errore quadratico medio (MSE)
# mean_absolute_error: calcola l'errore assoluto medio (MAE)
# r2_score: calcola il coefficiente di determinazione R²
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# warnings: modulo per gestire gli avvisi durante l'esecuzione
import warnings

# Disabilita gli avvisi per un output più pulito nella console
warnings.filterwarnings('ignore')

# ============================================
# SEZIONE 2: CONFIGURAZIONE VISUALIZZAZIONI
# ============================================

# Imposta lo stile predefinito per i grafici matplotlib
# 'seaborn-v0_8-darkgrid' è uno stile che include una griglia scura di sfondo
plt.style.use('seaborn-v0_8-darkgrid')

# Imposta la palette di colori per seaborn
# 'husl' è una palette di colori che mantiene la luminosità costante
sns.set_palette("husl")

# ============================================
# SEZIONE 3: STAMPA INTESTAZIONE PROGRAMMA
# ============================================

print("=" * 70)
print("PREDIZIONE PREZZI IMMOBILIARI - MACHINE LEARNING")
print("=" * 70)
print("Script Python completo con commenti dettagliati")
print("Data di esecuzione: 2024")
print("=" * 70)

# ============================================
# SEZIONE 4: CREAZIONE DATI SINTETICI
# ============================================

print("\n" + "=" * 70)
print("FASE 1: CREAZIONE DATI SINTETICI PER L'ESEMPIO")
print("=" * 70)
print("Poiché non abbiamo un dataset reale, creiamo dati sintetici")
print("simili a quelli di un dataset immobiliare reale.")

# Imposta il seed per la riproducibilità
# random.seed(42) garantisce che i numeri casuali siano sempre gli stessi
# 42 è un valore comunemente usato nella comunità ML
np.random.seed(42)

# Definisci il numero di campioni (immobili) nel dataset
n_samples = 1000
print(f"\nGenerazione di {n_samples} immobili sintetici...")

# Creazione di un dizionario con le features (caratteristiche) degli immobili
data = {
    # Area in metri quadri: distribuzione normale con media 150 e deviazione 50
    # np.random.normal genera numeri casuali da una distribuzione normale
    'Area': np.random.normal(150, 50, n_samples),
    
    # Numero di stanze: valori interi casuali tra 3 e 9
    # np.random.randint genera numeri interi casuali in un intervallo
    'NumStanze': np.random.randint(3, 10, n_samples),
    
    # Anno di costruzione: tra il 1950 e il 2019
    'AnnoCostruzione': np.random.randint(1950, 2020, n_samples),
    
    # Numero di bagni: tra 1 e 3
    'NumBagni': np.random.randint(1, 4, n_samples),
    
    # Zona: scelta casuale tra 4 categorie
    # np.random.choice seleziona casualmente da una lista di opzioni
    'Zona': np.random.choice(['Centro', 'Periferia', 'Residenziale', 'Commerciale'], n_samples),
    
    # Presenza giardino: Si o No
    'Giardino': np.random.choice(['Si', 'No'], n_samples),
    
    # Posti auto: 0, 1 o 2
    'PostiAuto': np.random.randint(0, 3, n_samples),
    
    # Stato dell'immobile: 3 categorie possibili
    'Stato': np.random.choice(['Nuovo', 'Ristrutturato', 'Da ristrutturare'], n_samples)
}

# Crea un DataFrame pandas dal dizionario
# Un DataFrame è una tabella bidimensionale simile a un foglio Excel
df = pd.DataFrame(data)

print("✓ Struttura dati creata con successo!")
print(f"  Dimensioni: {df.shape[0]} righe x {df.shape[1]} colonne")

# ============================================
# SEZIONE 5: CREAZIONE VARIABILE TARGET (PREZZO)
# ============================================

print("\nCreazione della variabile target (prezzo)...")
print("Il prezzo viene calcolato come combinazione lineare delle features")
print("con l'aggiunta di rumore casuale per simulare la realtà.")

# Calcola il prezzo base usando una formula lineare
prezzo_base = (
    df['Area'] * 1500 +           # 1500€ per metro quadro
    df['NumStanze'] * 20000 +     # 20.000€ per stanza
    (2024 - df['AnnoCostruzione']) * -500 +  # Deprezzamento di 500€ all'anno
    df['NumBagni'] * 15000 +      # 15.000€ per bagno
    np.random.normal(0, 50000, n_samples)  # Rumore casuale (errore di misura)
)

# Assegna il prezzo base al DataFrame
df['Prezzo'] = prezzo_base

print("\nApplicazione modifiche in base alle caratteristiche categoriali:")
print("- Zona Centro: +50% al prezzo")
print("- Zona Commerciale: +20% al prezzo")
print("- Con giardino: +10% al prezzo")
print("- Stato nuovo: +30% al prezzo")
print("- Da ristrutturare: -20% al prezzo")

# Modifica i prezzi in base alle caratteristiche categoriali
# df.loc[condizione, colonna] seleziona righe che soddisfano la condizione

# Aumenta prezzo del 50% per gli immobili in zona centrale
df.loc[df['Zona'] == 'Centro', 'Prezzo'] *= 1.5

# Aumenta prezzo del 20% per gli immobili in zona commerciale
df.loc[df['Zona'] == 'Commerciale', 'Prezzo'] *= 1.2

# Aumenta prezzo del 10% per gli immobili con giardino
df.loc[df['Giardino'] == 'Si', 'Prezzo'] *= 1.1

# Aumenta prezzo del 30% per gli immobili nuovi
df.loc[df['Stato'] == 'Nuovo', 'Prezzo'] *= 1.3

# Riduce prezzo del 20% per gli immobili da ristrutturare
df.loc[df['Stato'] == 'Da ristrutturare', 'Prezzo'] *= 0.8

print("✓ Variabile target 'Prezzo' creata con successo!")

# ============================================
# SEZIONE 6: ANALISI ESPLORATIVA DEI DATI (EDA)
# ============================================

print("\n" + "=" * 70)
print("FASE 2: ANALISI ESPLORATIVA DEI DATI (EDA)")
print("=" * 70)
print("L'EDA ci aiuta a comprendere la struttura e le caratteristiche dei dati.")
print("Visualizziamo distribuzioni, relazioni e statistiche descrittive.")

print("\n1. ANTEPRIMA DEL DATASET:")
print("-" * 40)
print("Prime 5 righe del DataFrame:")
print(df.head())  # head() mostra le prime n righe (default: 5)

print("\n2. INFORMAZIONI SULLE COLONNE:")
print("-" * 40)
print("Tipo di dati e valori non nulli per ogni colonna:")
print(df.info())  # info() mostra tipo dati, valori non nulli e uso memoria

print("\n3. STATISTICHE DESCRITTIVE:")
print("-" * 40)
print("Statistiche per le variabili numeriche (media, deviazione standard, min, max):")
print(df.describe().round(2))  # describe() calcola statistiche, round(2) arrotonda a 2 decimali

print("\n4. DISTRIBUZIONE DELLE VARIABILI CATEGORIALI:")
print("-" * 40)
# value_counts() conta le occorrenze di ogni valore in una colonna
print("Distribuzione per Zona:")
print(df['Zona'].value_counts())

print("\nDistribuzione per Giardino:")
print(df['Giardino'].value_counts())

print("\nDistribuzione per Stato:")
print(df['Stato'].value_counts())

# ============================================
# SEZIONE 7: VISUALIZZAZIONI GRAFICHE - PARTE 1
# ============================================

print("\n" + "=" * 70)
print("FASE 3: VISUALIZZAZIONI GRAFICHE - DISTRIBUZIONI")
print("=" * 70)

# Crea una figura con 2 grafici affiancati
# figsize=(12, 5) imposta la dimensione della figura: 12 pollici di larghezza, 5 di altezza
plt.figure(figsize=(12, 5))

# PRIMO GRAFICO: Istogramma della distribuzione dei prezzi
# subplot(1, 2, 1) crea un grafico in una griglia 1 riga x 2 colonne, posizione 1
plt.subplot(1, 2, 1)

# hist() crea un istogramma
plt.hist(df['Prezzo'], 
         bins=30,           # Numero di barre (bin) nell'istogramma
         edgecolor='black', # Colore del bordo delle barre
         alpha=0.7,         # Trasparenza (0=trasparente, 1=opaco)
         color='skyblue')   # Colore di riempimento delle barre

plt.title('Distribuzione dei Prezzi Immobiliari', fontsize=14, fontweight='bold')
plt.xlabel('Prezzo (€)', fontsize=12)
plt.ylabel('Numero di Immobili', fontsize=12)
plt.grid(True, alpha=0.3)  # Aggiunge una griglia con trasparenza 0.3

# Aggiunge una linea verticale in corrispondenza della media
plt.axvline(df['Prezzo'].mean(), color='red', linestyle='--', 
            label=f"Media: €{df['Prezzo'].mean():,.0f}")
plt.legend()  # Mostra la legenda

# SECONDO GRAFICO: Boxplot dei prezzi
plt.subplot(1, 2, 2)  # Posizione 2 nella griglia 1x2

# boxplot() crea un diagramma a scatola e baffi
# Mostra mediana, quartili e valori anomali
sns.boxplot(y=df['Prezzo'], color='lightgreen')
plt.title('Boxplot dei Prezzi', fontsize=14, fontweight='bold')
plt.ylabel('Prezzo (€)', fontsize=12)
plt.grid(True, alpha=0.3)

# tight_layout() migliora la spaziatura tra i grafici
plt.tight_layout()

# show() visualizza la figura nella finestra grafica
# In uno script Python, plt.show() apre una finestra con i grafici
plt.show()

print("✓ Grafici di distribuzione visualizzati!")
print("  L'istogramma mostra come sono distribuiti i prezzi.")
print("  Il boxplot mostra mediana, quartili e valori anomali.")

# ============================================
# SEZIONE 8: ANALISI DELLE CORRELAZIONI
# ============================================

print("\n" + "=" * 70)
print("FASE 4: ANALISI DELLE CORRELAZIONI")
print("=" * 70)
print("La matrice di correlazione mostra le relazioni lineari tra variabili.")
print("Valori vicini a 1 indicano forte correlazione positiva.")
print("Valori vicini a -1 indicano forte correlazione negativa.")
print("Valori vicini a 0 indicano nessuna correlazione lineare.")

# Seleziona solo le variabili numeriche per l'analisi di correlazione
variabili_numeriche = ['Area', 'NumStanze', 'AnnoCostruzione', 'NumBagni', 'PostiAuto', 'Prezzo']

# Calcola la matrice di correlazione di Pearson
# corr() calcola i coefficienti di correlazione tra tutte le coppie di colonne
matrice_correlazione = df[variabili_numeriche].corr()

print("\nMatrice di correlazione (coefficienti di Pearson):")
print(matrice_correlazione.round(2))  # round(2) arrotonda a 2 decimali

# Visualizzazione della matrice di correlazione come heatmap
plt.figure(figsize=(10, 8))

# heatmap() crea una mappa di calore
sns.heatmap(matrice_correlazione, 
            annot=True,       # Mostra i valori numerici nelle celle
            cmap='coolwarm',  # Schema di colori: blu per valori negativi, rosso per positivi
            center=0,         # Centro della scala dei colori a 0
            square=True,      # Celle quadrate
            fmt='.2f',        # Formato numeri: 2 decimali
            linewidths=1,     # Spessore delle linee tra le celle
            cbar_kws={"shrink": 0.8})  # Riduce la dimensione della barra dei colori

plt.title('Matrice di Correlazione tra Variabili Numeriche', 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

print("\n✓ Matrice di correlazione visualizzata!")
print("  Osservazioni:")
print("  - Area e Prezzo: forte correlazione positiva (prevedibile)")
print("  - AnnoCostruzione e Prezzo: correlazione negativa (immobili più vecchi costano meno)")
print("  - NumStanze e NumBagni: correlazione positiva (case più grandi hanno più bagni)")

# ============================================
# SEZIONE 9: PREPARAZIONE DATI PER MACHINE LEARNING
# ============================================

print("\n" + "=" * 70)
print("FASE 5: PREPARAZIONE DATI PER MACHINE LEARNING")
print("=" * 70)
print("Prima di addestrare i modelli, dobbiamo preparare i dati:")
print("1. Separare features (X) e target (y)")
print("2. Identificare variabili numeriche e categoriche")
print("3. Dividere in training set e test set")

# 1. SEPARAZIONE FEATURES E TARGET
print("\n1. SEPARAZIONE FEATURES E TARGET:")
print("-" * 40)

# X: variabili indipendenti (features) - tutto tranne la colonna 'Prezzo'
# axis=1 indica che stiamo eliminando una colonna, non una riga
X = df.drop('Prezzo', axis=1)

# y: variabile dipendente (target) - solo la colonna 'Prezzo'
y = df['Prezzo']

print(f"Features (X): {X.shape[0]} immobili, {X.shape[1]} caratteristiche")
print(f"Target (y): {len(y)} valori")
print(f"Features disponibili: {list(X.columns)}")

# 2. IDENTIFICAZIONE TIPI DI FEATURES
print("\n2. IDENTIFICAZIONE TIPI DI FEATURES:")
print("-" * 40)

# Features numeriche: valori continui o discreti
features_numeriche = ['Area', 'NumStanze', 'AnnoCostruzione', 'NumBagni', 'PostiAuto']
print(f"Features numeriche ({len(features_numeriche)}): {features_numeriche}")

# Features categoriche: valori testuali o categorie
features_categoriche = ['Zona', 'Giardino', 'Stato']
print(f"Features categoriche ({len(features_categoriche)}): {features_categoriche}")

# 3. DIVISIONE TRAINING SET E TEST SET
print("\n3. DIVISIONE TRAINING SET E TEST SET:")
print("-" * 40)
print("Dividiamo i dati in:")
print("- Training set (80%): per addestrare il modello")
print("- Test set (20%): per valutare le performance su dati non visti")

# train_test_split divide casualmente i dati
X_train, X_test, y_train, y_test = train_test_split(
    X,                      # Features
    y,                      # Target  
    test_size=0.2,          # 20% dei dati per il test set
    random_state=42,        # Seed per riproducibilità
    shuffle=True            # Mescola i dati prima della divisione
)

print(f"✓ Divisione completata!")
print(f"  Training set: {X_train.shape[0]} immobili ({X_train.shape[0]/len(X)*100:.0f}%)")
print(f"  Test set: {X_test.shape[0]} immobili ({X_test.shape[0]/len(X)*100:.0f}%)")

# Mostra un esempio dal training set
print(f"\nEsempio dal training set (prima riga):")
print(X_train.iloc[0])  # iloc[0] seleziona la prima riga

# ============================================
# SEZIONE 10: PIPELINE DI PREPROCESSING
# ============================================

print("\n" + "=" * 70)
print("FASE 6: CREAZIONE PIPELINE DI PREPROCESSING")
print("=" * 70)
print("Il preprocessing prepara i dati per i modelli ML:")
print("1. Per variabili numeriche: gestione valori mancanti + normalizzazione")
print("2. Per variabili categoriche: gestione valori mancanti + one-hot encoding")
print("3. Combinazione delle trasformazioni con ColumnTransformer")

# PIPELINE PER VARIABILI NUMERICHE
print("\n1. PIPELINE PER VARIABILI NUMERICHE:")
print("-" * 40)

numeric_transformer = Pipeline(steps=[
    # Passo 1: Imputazione valori mancanti
    # SimpleImputer sostituisce i valori NaN con la mediana della colonna
    ('imputer', SimpleImputer(strategy='median')),
    
    # Passo 2: Standardizzazione (normalizzazione)
    # StandardScaler trasforma i dati: media = 0, deviazione standard = 1
    # Importante per molti algoritmi ML che assumono dati standardizzati
    ('scaler', StandardScaler())
])

print("Pipeline numerica creata: SimpleImputer -> StandardScaler")
print("  SimpleImputer: sostituisce valori mancanti con la mediana")
print("  StandardScaler: normalizza i dati (media=0, dev.std=1)")

# PIPELINE PER VARIABILI CATEGORICHE
print("\n2. PIPELINE PER VARIABILI CATEGORICHE:")
print("-" * 40)

categorical_transformer = Pipeline(steps=[
    # Passo 1: Imputazione valori mancanti
    # strategy='most_frequent' sostituisce NaN con il valore più comune (moda)
    ('imputer', SimpleImputer(strategy='most_frequent')),
    
    # Passo 2: One-Hot Encoding
    # Trasforma variabili categoriche in variabili binarie (0/1)
    # Esempio: 'Zona' con valori ['Centro', 'Periferia'] diventa:
    #   Zona_Centro: [1, 0]
    #   Zona_Periferia: [0, 1]
    ('onehot', OneHotEncoder(handle_unknown='ignore',  # Ignora categorie non viste in training
                            sparse_output=False))      # Output come array denso (non sparse matrix)
])

print("Pipeline categorica creata: SimpleImputer -> OneHotEncoder")
print("  SimpleImputer: sostituisce valori mancanti con la moda")
print("  OneHotEncoder: crea colonne binarie per ogni categoria")

# COMBINAZIONE DELLE PIPELINE
print("\n3. COMBINAZIONE CON COLUMNTRANSFORMER:")
print("-" * 40)

# ColumnTransformer applica pipeline diverse a gruppi di colonne diversi
preprocessor = ColumnTransformer(
    transformers=[
        # Applica numeric_transformer alle colonne in features_numeriche
        ('num', numeric_transformer, features_numeriche),
        
        # Applica categorical_transformer alle colonne in features_categoriche
        ('cat', categorical_transformer, features_categoriche)
    ])

print("✓ Preprocessore completo creato!")
print("  Applicherà automaticamente le trasformazioni appropriate a ogni tipo di feature")

# ============================================
# SEZIONE 11: DEFINIZIONE MODELLI DI MACHINE LEARNING
# ============================================

print("\n" + "=" * 70)
print("FASE 7: DEFINIZIONE MODELLI DI MACHINE LEARNING")
print("=" * 70)
print("Proveremo 4 diversi algoritmi di regressione:")
print("1. Random Forest: ensemble di alberi decisionali")
print("2. Gradient Boosting: ensemble sequenziale che corregge errori")
print("3. Ridge Regression: regressione lineare con regolarizzazione L2")
print("4. Lasso Regression: regressione lineare con regolarizzazione L1")

# Dizionario che associa nomi dei modelli alle loro istanze
modelli = {
    # RANDOM FOREST REGRESSOR
    # Ensemble di alberi decisionali, ogni albero è addestrato su un subset casuale dei dati
    # I risultati di tutti gli alberi vengono combinati (media) per la predizione finale
    # Vantaggi: robusto, non necessita di feature scaling, gestisce bene dati non lineari
    'Random Forest': RandomForestRegressor(
        n_estimators=100,   # Numero di alberi nella foresta
        random_state=42,    # Seed per riproducibilità
        n_jobs=-1           # Usa tutti i core della CPU disponibili
    ),
    
    # GRADIENT BOOSTING REGRESSOR
    # Ensemble sequenziale: ogni nuovo albero corregge gli errori degli alberi precedenti
    # Vantaggi: spesso molto accurato, buona capacità di generalizzazione
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=100,   # Numero di alberi
        random_state=42,    # Seed per riproducibilità
        learning_rate=0.1   # Tasso di apprendimento (quanto ogni albero contribuisce)
    ),
    
    # RIDGE REGRESSION
    # Regressione lineare con regolarizzazione L2 (somma dei quadrati dei coefficienti)
    # Penalizza coefficienti grandi per ridurre l'overfitting
    # Vantaggi: semplice, interpretabile, buono quando ci sono molte features correlate
    'Ridge Regression': Ridge(
        alpha=1.0,          # Forza della regolarizzazione (maggiore = più regolarizzazione)
        random_state=42     # Seed per riproducibilità
    ),
    
    # LASSO REGRESSION  
    # Regressione lineare con regolarizzazione L1 (somma dei valori assoluti dei coefficienti)
    # Può portare alcuni coefficienti a zero, effettuando selezione delle features
    # Vantaggi: seleziona automaticamente le features più importanti
    'Lasso Regression': Lasso(
        alpha=1.0,          # Forza della regolarizzazione
        random_state=42     # Seed per riproducibilità
    )
}

print("\nModelli definiti con successo!")
for nome, modello in modelli.items():
    print(f"  ✓ {nome}")

# ============================================
# SEZIONE 12: ADDESTRAMENTO E VALUTAZIONE MODELLI
# ============================================

print("\n" + "=" * 70)
print("FASE 8: ADDESTRAMENTO E VALUTAZIONE MODELLI")
print("=" * 70)
print("Per ogni modello:")
print("1. Creiamo una pipeline che combina preprocessing e modello")
print("2. Addestriamo sul training set")
print("3. Valutiamo sul test set")
print("4. Calcoliamo metriche di performance")

# Lista per raccogliere i risultati di tutti i modelli
risultati = []

print("\nInizio addestramento dei modelli...")
print("-" * 50)

# Ciclo su tutti i modelli definiti nel dizionario
for nome_modello, modello in modelli.items():
    print(f"\n• MODELLO: {nome_modello}")
    print("  " + "-" * 30)
    
    # 1. CREAZIONE PIPELINE COMPLETA
    # La pipeline sequenzializza preprocessing e modello
    pipeline_completa = Pipeline(steps=[
        ('preprocessor', preprocessor),  # Passo 1: preprocessing
        ('regressor', modello)           # Passo 2: modello ML
    ])
    
    print("  ✓ Pipeline creata: Preprocessing → Modello")
    
    # 2. ADDESTRAMENTO DEL MODELLO
    print("  Addestramento in corso...", end=' ', flush=True)
    
    # fit() addestra il modello sui dati di training
    # Internamente:
    # 1. Applica il preprocessore ai dati di training
    # 2. Addestra il modello sui dati preprocessati
    pipeline_completa.fit(X_train, y_train)
    
    print("Completato!")
    
    # 3. PREDIZIONI SUL TEST SET
    print("  Predizione sul test set...", end=' ', flush=True)
    
    # predict() usa il modello addestrato per fare previsioni su dati nuovi
    y_pred = pipeline_completa.predict(X_test)
    
    print(f"Completata ({len(y_pred)} predizioni)")
    
    # 4. CALCOLO METRICHE DI VALUTAZIONE
    print("  Calcolo metriche di valutazione...")
    
    # Mean Squared Error (MSE): media dei quadrati degli errori
    # Penalizza maggiormente gli errori grandi
    mse = mean_squared_error(y_test, y_pred)
    
    # Root Mean Squared Error (RMSE): radice quadrata di MSE
    # Ha la stessa unità di misura del target (€), più interpretabile
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error (MAE): media dei valori assoluti degli errori
    # Meno sensibile agli outliers rispetto a MSE
    mae = mean_absolute_error(y_test, y_pred)
    
    # R² Score (Coefficiente di determinazione)
    # Misura quanto bene il modello spiega la varianza dei dati
    # Range: 0-1 (1 = perfetto, 0 = peggio di un modello che predice sempre la media)
    r2 = r2_score(y_test, y_pred)
    
    # 5. VALIDAZIONE INCROCIATA (per una stima più robusta)
    print("  Validazione incrociata (5-fold)...", end=' ', flush=True)
    
    # cross_val_score esegue la validazione incrociata k-fold
    # Divide i dati in k parti (fold), addestra su k-1 parti, testa sulla parte rimanente
    # Ripete k volte e calcola la media dei risultati
    punteggi_cv = cross_val_score(
        pipeline_completa,  # Pipeline da valutare
        X_train, y_train,   # Dati su cui fare cross-validation
        cv=5,               # 5 fold (divisioni)
        scoring='r2',       # Metrica da ottimizzare (R²)
        n_jobs=-1           # Usa tutti i core della CPU
    )
    
    print(f"Completata")
    
    # 6. SALVATAGGIO RISULTATI
    risultati.append({
        'Modello': nome_modello,
        'R² Score': r2,
        'RMSE': rmse,
        'MAE': mae,
        'CV R² Mean': punteggi_cv.mean(),  # Media dei punteggi CV
        'CV R² Std': punteggi_cv.std()     # Deviazione standard dei punteggi CV
    })
    
    # 7. STAMPA RISULTATI DETTAGLIATI
    print("\n  RISULTATI:")
    print(f"    • R² Score: {r2:.4f}")
    print(f"      - Interpretazione: Il modello spiega il {r2*100:.1f}% della varianza")
    print(f"      - Scala: 0 (pessimo) a 1 (perfetto)")
    
    print(f"    • RMSE: {rmse:,.0f} €")
    print(f"      - Errore quadratico medio in euro")
    print(f"      - Errore tipico di predizione: ±{rmse:,.0f} €")
    
    print(f"    • MAE: {mae:,.0f} €")
    print(f"      - Errore assoluto medio in euro")
    print(f"      - Errore medio senza considerare la direzione")
    
    print(f"    • Validazione incrociata (5-fold):")
    print(f"      - R² medio: {punteggi_cv.mean():.4f}")
    print(f"      - Deviazione standard: ±{punteggi_cv.std():.4f}")
    print(f"      - Range: [{punteggi_cv.min():.4f}, {punteggi_cv.max():.4f}]")

# ============================================
# SEZIONE 13: ANALISI E CONFRONTO RISULTATI
# ============================================

print("\n" + "=" * 70)
print("FASE 9: ANALISI E CONFRONTO RISULTATI")
print("=" * 70)

# Converti la lista di risultati in DataFrame pandas per analisi più facile
df_risultati = pd.DataFrame(risultati)

print("\n1. TABELLA RIASSUNTIVA DEI RISULTATI:")
print("-" * 50)

# Ordina i modelli per R² Score (dal migliore al peggiore)
df_risultati_ordinato = df_risultati.sort_values('R² Score', ascending=False)
print(df_risultati_ordinato.to_string(index=False))

# Identifica il modello migliore
indice_migliore = df_risultati['R² Score'].idxmax()
modello_migliore = df_risultati.loc[indice_migliore, 'Modello']
miglior_r2 = df_risultati.loc[indice_migliore, 'R² Score']
miglior_rmse = df_risultati.loc[indice_migliore, 'RMSE']

print(f"\n2. MIGLIORE MODELLO TROVATO:")
print("-" * 50)
print(f"Modello: {modello_migliore}")
print(f"R² Score: {miglior_r2:.4f} (spiega il {miglior_r2*100:.1f}% della varianza)")
print(f"RMSE: {miglior_rmse:,.0f} €")
print(f"MAE: {df_risultati.loc[indice_migliore, 'MAE']:,.0f} €")

# Valutazione qualitativa della performance
print(f"\n3. VALUTAZIONE QUALITATIVA:")
print("-" * 50)

if miglior_r2 > 0.9:
    print("✓ ECCELLENTE: Il modello spiega più del 90% della varianza")
    print("  Performance eccezionale, quasi perfetta!")
elif miglior_r2 > 0.7:
    print("✓ MOLTO BUONO: Il modello spiega più del 70% della varianza")
    print("  Performance solida, adatta per applicazioni reali")
elif miglior_r2 > 0.5:
    print("✓ ACCETTABILE: Il modello spiega più del 50% della varianza")
    print("  Performance decente, ma c'è spazio per miglioramenti")