#!/usr/bin/env python
# coding: utf-8

# In[2]:


# ================================
# 📌 IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx


# In[3]:


# --- 1. DATA PREPARATION & MERGING ---
admissions = pd.read_csv("C:\\Users\\HP\\Downloads\\ADMISSIONS.csv")
admissions.head(5)


# In[4]:


patients = pd.read_csv("C:\\Users\\HP\\Downloads\\PATIENTS.csv")
patients.head(5)


# In[5]:


icustays = pd.read_csv("C:\\Users\\HP\\Downloads\\ICUSTAYS.csv")
icustays.head(5)


# In[6]:


admissions['admittime'] = pd.to_datetime(admissions['admittime'])
admissions['admittime']


# In[7]:


patients['dob'] = pd.to_datetime(patients['dob'])
patients['dob']


# In[8]:


df = pd.merge(admissions, patients[['subject_id', 'gender', 'dob']], on='subject_id', how='left')
df 


# In[99]:


df['age'] = (df['admittime'].dt.year - df['dob'].dt.year)
df['age'] 


# In[100]:


df.loc[df['age'] > 100, 'age'] = 90 
df.loc[df['age'] > 100, 'age']


# In[98]:


# Define Care States: Admission -> [ICU/Ward] -> [Home/Expired]
icu_set = set(icustays['hadm_id'])
icu_set



# In[101]:


df['pathway'] = df.apply(lambda x: ['Admission', 'ICU' if x['hadm_id'] in icu_set else 'Ward', 
                                   'Expired' if x['hospital_expire_flag'] == 1 else 'Home'], axis=1)
df['pathway'] 


# In[102]:


# Transition Matrix Logic
states = ['Admission', 'Ward', 'ICU', 'Home', 'Expired']
states


# In[103]:


transitions = [t for p in df['pathway'] for t in zip(p, p[1:])]
transitions


# In[104]:


P = pd.crosstab(*zip(*transitions), normalize='index').reindex(index=states, columns=states, fill_value=0)
P


# In[105]:


P.loc['Home', 'Home'], P.loc['Expired', 'Expired'] = 1.0, 1.0
P.loc['Home', 'Home'], P.loc['Expired', 'Expired'] 


# In[12]:


# --- 2. GLOBAL STYLING ---
plt.rcParams.update({
    'font.family': 'serif',
    'axes.edgecolor': 'black',
    'axes.linewidth': 1.5,
    'xtick.color': 'black',
    'ytick.color': 'black'
})



# In[32]:


# Define Care States: Admission -> [ICU/Ward] -> [Home/Expired]
icu_ids = set(icustays['hadm_id'])
def get_path(row):
    path = ['Admission']
    path.append('ICU' if row['hadm_id'] in icu_ids else 'Ward')
    path.append('Expired' if row['hospital_expire_flag'] == 1 else 'Home')
    return path
df['pathway'] = df.apply(get_path, axis=1)
df['pathway']


# In[35]:


# --- 2. TRANSITION MATRIX CALCULATION ---
all_states = ['Admission', 'Ward', 'ICU', 'Home', 'Expired']
trans_list = []
for p in df['pathway']:
    for i in range(len(p)-1):
        trans_list.append((p[i], p[i+1]))

df_trans = pd.DataFrame(trans_list, columns=['From', 'To'])
df_trans


# In[36]:


matrix = pd.crosstab(df_trans['From'], df_trans['To'], normalize='index')
matrix


# In[37]:


matrix = matrix.reindex(index=all_states, columns=all_states, fill_value=0)
matrix


# In[38]:


matrix.loc['Home', 'Home'] = 1.0; matrix.loc['Expired', 'Expired'] = 1.0
matrix.loc['Home', 'Home'] 


# In[49]:


# --- 3. GLOBAL STYLING (Black Axes & High-Res) ---
plt.rcParams.update({
    'font.family': 'serif',
    'axes.edgecolor': 'black',
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.dpi': 300
})


# In[50]:


# Helper function to fix the 'unstack normalize' error
def get_norm_df(df_in, group_cols):
    counts = df_in.groupby(group_cols).size().unstack(fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0)


# In[ ]:





# In[14]:


# --- 3. THE 8 SCIENTIFIC GRAPHS ---

# G1: Stochastic Transition Heatmap (The Foundation)
plt.figure(figsize=(7, 5))
sns.heatmap(P, annot=True, cmap='Blues', fmt='.2f', cbar_kws={'label': 'Probability ($P_{ij}$)'})
plt.title("Care Pathway Transition Matrix", fontweight='bold')
plt.savefig("G1_Heatmap.png", dpi=300)



# In[93]:


# G2: Patient Flow Network Diagram
plt.figure(figsize=(11, 6))
G = nx.DiGraph()
for i in matrix.index:
    for j in matrix.columns:
        if matrix.loc[i, j] > 0.01 and i != j: G.add_edge(i, j, weight=matrix.loc[i, j])
pos = {'Admission': (0, 1), 'Ward': (1, 2), 'ICU': (1, 0), 'Home': (2, 2), 'Expired': (2, 0)}
nx.draw(G, pos, with_labels=True, node_size=4000, node_color='white', edgecolors='black', 
        font_weight='bold', arrowsize=30, width=[G[u][v]['weight']*8 for u,v in G.edges()])
plt.title("Clinical Transition Network Diagram")
plt.savefig("G2_Network.png", dpi=300)


# In[24]:


# G3: Cumulative Outcome Simulation (Abstract: "Simulate Scenarios")
v = np.array([1, 0, 0, 0, 0])
preds = [np.dot(v, np.linalg.matrix_power(P.values, n)) for n in range(1, 8)]
plt.figure(figsize=(8, 4))
plt.plot(range(1, 8), [r[3] for r in preds], 'g-o', label='Prob(Recovery)')
plt.plot(range(1, 8), [r[4] for r in preds], 'r-s', label='Prob(Mortality)')
plt.fill_between(range(1, 8), [r[3] for r in preds], color='green', alpha=0.1)
plt.title("Multi-step Prediction of Recovery vs Mortality", fontweight='bold')
plt.legend(); plt.savefig("G3_Prediction.png", dpi=300)


# In[78]:


# G4: Gender-Stratified Risk (Fixing the Error)
g_out = get_norm_df(df, ['gender', 'hospital_expire_flag'])
g_out.plot(kind='bar', stacked=True, color=['#4C72B0', '#C44E52'], edgecolor='black', figsize=(10, 4))
plt.title("Transition Hazard by Gender"); plt.xticks(rotation=0)
plt.legend(['Home', 'Expired']); plt.savefig("m_g4_gender.png")


# In[95]:


# G5: Resource Occupancy (Dwell Time)
plt.figure(figsize=(10, 4))
sns.histplot(icustays['los'], kde=True, color='black', bins=30)
plt.title("ICU State Sojourn Time (Resource Planning)")
plt.savefig("m_g5_dwell.png")


# In[71]:


# G6: Age-Cohort Risk Analysis
df['age_cat'] = pd.cut(df['age'], bins=[0, 45, 65, 100], labels=['Young', 'Adult', 'Senior'])
a_out = get_norm_df(df, ['age_cat', 'hospital_expire_flag'])
a_out.plot(kind='bar', color=['#55A868', '#C44E52'], edgecolor='black', figsize=(10, 3))
plt.title("Ortality Prediction by Demographic Cohort"); plt.xticks(rotation=0)
plt.savefig("m_g6_age.png")


# In[72]:


# G7: Absorption Steady-State (Long-term Fate)
steady = np.linalg.matrix_power(P.values, 50)[0]
plt.figure(figsize=(10, 3))
plt.bar(['Home', 'Expired'], [steady[3], steady[4]], color=['#55A868', '#C44E52'], edgecolor='black', width=0.5)
plt.title("Long-term Absorption Probability", fontweight='bold')
plt.savefig("G7_Steady.png", dpi=300)



# In[68]:


# G8: Diagnosis Outcomes (Fixing the Error)
top_d = df['diagnosis'].value_counts().nlargest(5).index
d_out = get_norm_df(df[df['diagnosis'].isin(top_d)], ['diagnosis', 'hospital_expire_flag'])
d_out.plot(kind='barh', stacked=True, color=['#F4A261', '#264653'], edgecolor='black', figsize=(10, 3))
plt.title("Chronic Condition Pathway Hazard Analysis")
plt.legend(['Home', 'Expired'], loc='lower right')
plt.savefig("m_g8_diagnosis.png")


# In[ ]:




