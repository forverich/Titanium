# ============================================================
# Python Project 2 - Interactive Web App with Streamlit & Plotly
# Dataset: Titanic
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------- Page configuration ----------
st.set_page_config(
    page_title="Titanic Data Analysis",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Load data ----------
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    df = pd.read_csv(url)
    # Clean data
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna('S')
    df['Cabin'] = df['Cabin'].fillna('Unknown')
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['AgeGroup'] = pd.cut(df['Age'],
                            bins=[0, 12, 18, 35, 60, 100],
                            labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])
    df['Survived_Label'] = df['Survived'].map({0: 'Died', 1: 'Survived'})
    df['Pclass_Label'] = df['Pclass'].map({1: '1st Class', 2: '2nd Class', 3: '3rd Class'})
    return df

df = load_data()

# ---------- Sidebar - Filters ----------
st.sidebar.title("🎛️ Filters")
st.sidebar.markdown("Use the filters below to explore the data interactively.")

# Filter by class
selected_class = st.sidebar.multiselect(
    "Select Passenger Class:",
    options=df['Pclass_Label'].unique(),
    default=df['Pclass_Label'].unique()
)

# Filter by gender
selected_gender = st.sidebar.multiselect(
    "Select Gender:",
    options=df['Sex'].unique(),
    default=df['Sex'].unique()
)

# Filter by age range
age_range = st.sidebar.slider(
    "Select Age Range:",
    min_value=int(df['Age'].min()),
    max_value=int(df['Age'].max()),
    value=(int(df['Age'].min()), int(df['Age'].max()))
)

# Filter by embarked port
selected_embark = st.sidebar.multiselect(
    "Select Embarkation Port:",
    options=df['Embarked'].unique(),
    default=df['Embarked'].unique()
)

# Apply filters
df_filtered = df[
    (df['Pclass_Label'].isin(selected_class)) &
    (df['Sex'].isin(selected_gender)) &
    (df['Age'].between(age_range[0], age_range[1])) &
    (df['Embarked'].isin(selected_embark))
]

# ---------- Main page ----------
st.title("🚢 Titanic Survival Analysis Dashboard")
st.markdown("""
This interactive dashboard explores the famous **Titanic dataset**, analyzing factors
that influenced passenger survival. Use the sidebar filters to customize your view.
""")

# ---------- Key metrics ----------
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Passengers", f"{len(df_filtered):,}")
with col2:
    survival_rate = df_filtered['Survived'].mean() * 100
    st.metric("Survival Rate", f"{survival_rate:.1f}%")
with col3:
    avg_age = df_filtered['Age'].mean()
    st.metric("Average Age", f"{avg_age:.1f} years")
with col4:
    avg_fare = df_filtered['Fare'].mean()
    st.metric("Average Fare", f"${avg_fare:.2f}")

st.markdown("---")

# ---------- Tabs for organizing 12 plots ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "👥 Demographics",
    "💰 Class & Fare",
    "🔍 Deep Analysis"
])

# ============================================================
# TAB 1: OVERVIEW (3 plots)
# ============================================================
with tab1:
    st.header("Overview of Survival")

    # Plot 1: Pie chart - Survival rate
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Plot 1: Overall Survival Distribution")
        survival_counts = df_filtered['Survived_Label'].value_counts()
        fig1 = px.pie(
            values=survival_counts.values,
            names=survival_counts.index,
            color=survival_counts.index,
            color_discrete_map={'Survived': '#2ecc71', 'Died': '#e74c3c'},
            hole=0.4
        )
        fig1.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig1, use_container_width=True)
        st.caption("Most passengers did not survive the disaster.")

    # Plot 2: Bar chart - Survival by gender
    with col2:
        st.subheader("Plot 2: Survival Count by Gender")
        gender_survival = df_filtered.groupby(['Sex', 'Survived_Label']).size().reset_index(name='Count')
        fig2 = px.bar(
            gender_survival,
            x='Sex',
            y='Count',
            color='Survived_Label',
            barmode='group',
            color_discrete_map={'Survived': '#2ecc71', 'Died': '#e74c3c'},
            text='Count'
        )
        fig2.update_traces(textposition='outside')
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Female passengers had a much higher survival rate than male.")

    # Plot 3: Stacked bar - Survival by class
    st.subheader("Plot 3: Survival by Passenger Class (Stacked)")
    class_survival = df_filtered.groupby(['Pclass_Label', 'Survived_Label']).size().reset_index(name='Count')
    fig3 = px.bar(
        class_survival,
        x='Pclass_Label',
        y='Count',
        color='Survived_Label',
        color_discrete_map={'Survived': '#2ecc71', 'Died': '#e74c3c'},
        text='Count'
    )
    fig3.update_layout(xaxis_title="Passenger Class", yaxis_title="Number of Passengers")
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("First-class passengers had higher chances of survival.")

# ============================================================
# TAB 2: DEMOGRAPHICS (3 plots)
# ============================================================
with tab2:
    st.header("Passenger Demographics")

    # Plot 4: Histogram - Age distribution
    st.subheader("Plot 4: Age Distribution by Survival Status")
    fig4 = px.histogram(
        df_filtered,
        x='Age',
        color='Survived_Label',
        nbins=30,
        marginal='box',
        color_discrete_map={'Survived': '#2ecc71', 'Died': '#e74c3c'},
        opacity=0.7
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("Children had a slightly higher survival rate than adults.")

    col1, col2 = st.columns(2)

    # Plot 5: Box plot - Age by class
    with col1:
        st.subheader("Plot 5: Age Distribution by Class")
        fig5 = px.box(
            df_filtered,
            x='Pclass_Label',
            y='Age',
            color='Pclass_Label',
            points='all'
        )
        st.plotly_chart(fig5, use_container_width=True)
        st.caption("First-class passengers tended to be older.")

    # Plot 6: Bar chart - Age groups survival
    with col2:
        st.subheader("Plot 6: Survival Rate by Age Group")
        age_group_survival = df_filtered.groupby('AgeGroup', observed=True)['Survived'].mean().reset_index()
        age_group_survival['Survival_Rate'] = age_group_survival['Survived'] * 100
        fig6 = px.bar(
            age_group_survival,
            x='AgeGroup',
            y='Survival_Rate',
            color='Survival_Rate',
            color_continuous_scale='RdYlGn',
            text='Survival_Rate'
        )
        fig6.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig6.update_layout(yaxis_title="Survival Rate (%)")
        st.plotly_chart(fig6, use_container_width=True)
        st.caption("Children had the highest survival rate.")

# ============================================================
# TAB 3: CLASS & FARE (3 plots)
# ============================================================
with tab3:
    st.header("Class and Fare Analysis")

    # Plot 7: Scatter - Age vs Fare
    st.subheader("Plot 7: Age vs Fare (colored by Survival)")
    fig7 = px.scatter(
        df_filtered,
        x='Age',
        y='Fare',
        color='Survived_Label',
        size='FamilySize',
        hover_data=['Name', 'Pclass_Label'],
        color_discrete_map={'Survived': '#2ecc71', 'Died': '#e74c3c'},
        opacity=0.6
    )
    st.plotly_chart(fig7, use_container_width=True)
    st.caption("Higher fares are associated with higher survival rates.")

    col1, col2 = st.columns(2)

    # Plot 8: Violin plot - Fare by class
    with col1:
        st.subheader("Plot 8: Fare Distribution by Class")
        fig8 = px.violin(
            df_filtered,
            x='Pclass_Label',
            y='Fare',
            color='Pclass_Label',
            box=True,
            points='outliers'
        )
        st.plotly_chart(fig8, use_container_width=True)
        st.caption("First-class fares were significantly higher.")

    # Plot 9: Sunburst - Class > Gender > Survival
    with col2:
        st.subheader("Plot 9: Class → Gender → Survival")
        fig9 = px.sunburst(
            df_filtered,
            path=['Pclass_Label', 'Sex', 'Survived_Label'],
            color='Survived',
            color_continuous_scale='RdYlGn'
        )
        st.plotly_chart(fig9, use_container_width=True)
        st.caption("Hierarchical view of survival across class and gender.")

# ============================================================
# TAB 4: DEEP ANALYSIS (3 plots)
# ============================================================
with tab4:
    st.header("Deep Analysis")

    # Plot 10: Heatmap - Correlation matrix
    st.subheader("Plot 10: Correlation Heatmap")
    numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'IsAlone']
    corr = df_filtered[numeric_cols].corr()
    fig10 = px.imshow(
        corr,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        aspect='auto',
        zmin=-1, zmax=1
    )
    st.plotly_chart(fig10, use_container_width=True)
    st.caption("Fare and Pclass are strongly correlated with survival.")

    col1, col2 = st.columns(2)

    # Plot 11: Bar - Family size vs survival rate
    with col1:
        st.subheader("Plot 11: Family Size vs Survival Rate")
        fam_survival = df_filtered.groupby('FamilySize')['Survived'].agg(['mean', 'count']).reset_index()
        fam_survival.columns = ['FamilySize', 'SurvivalRate', 'Count']
        fam_survival['SurvivalRate'] = fam_survival['SurvivalRate'] * 100
        fig11 = px.bar(
            fam_survival,
            x='FamilySize',
            y='SurvivalRate',
            color='Count',
            color_continuous_scale='Viridis',
            text='SurvivalRate'
        )
        fig11.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig11.update_layout(yaxis_title="Survival Rate (%)")
        st.plotly_chart(fig11, use_container_width=True)
        st.caption("Small families (2-4 members) had highest survival rates.")

    # Plot 12: Grouped bar - Embarked port analysis
    with col2:
        st.subheader("Plot 12: Survival by Embarkation Port")
        embark_map = {'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'}
        df_temp = df_filtered.copy()
        df_temp['Port'] = df_temp['Embarked'].map(embark_map)
        embark_survival = df_temp.groupby(['Port', 'Survived_Label']).size().reset_index(name='Count')
        fig12 = px.bar(
            embark_survival,
            x='Port',
            y='Count',
            color='Survived_Label',
            barmode='group',
            color_discrete_map={'Survived': '#2ecc71', 'Died': '#e74c3c'},
            text='Count'
        )
        fig12.update_traces(textposition='outside')
        st.plotly_chart(fig12, use_container_width=True)
        st.caption("Cherbourg passengers had a higher survival rate.")

# ---------- Data preview ----------
st.markdown("---")
with st.expander("📋 View Raw Data"):
    st.dataframe(df_filtered, use_container_width=True)
    st.caption(f"Showing {len(df_filtered)} of {len(df)} passengers after filtering.")

# ---------- Footer ----------
st.markdown("---")
st.markdown("""
**Python Project 2** | MATLAB & Python Course | Vietnamese-German University
Built with ❤️ using Streamlit and Plotly
""")
