import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

COLORS = {
    'primary': '#378ADD',
    'danger': '#E24B4A',
    'success': '#1D9E75',
    'warning': '#EF9F27',
    'purple': '#7F77DD',
    'gray': '#888780',
}


def load_data():
    df1 = pd.read_csv(BASE_DIR / 'Unemployment in India.csv')
    df2 = pd.read_csv(BASE_DIR / 'Unemployment_Rate_upto_11_2020.csv')

    for df in [df1, df2]:
        df.columns = df.columns.str.strip()
        df.rename(columns={
            'Estimated Unemployment Rate (%)': 'Unemployment_Rate',
            'Estimated Employed': 'Employed',
            'Estimated Labour Participation Rate (%)': 'Labour_Participation_Rate',
        }, inplace=True)
        for col in df.select_dtypes('object').columns:
            df[col] = df[col].astype(str).str.strip()
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        df.dropna(subset=['Unemployment_Rate'], inplace=True)

    df1 = df1.dropna(subset=['Date']).reset_index(drop=True)
    df2 = df2.dropna(subset=['Date']).reset_index(drop=True)

    return df1, df2


@st.cache_data
def get_metrics(df1, df2):
    monthly_avg = (
        df1.groupby('Date')['Unemployment_Rate']
        .mean()
        .reset_index()
        .sort_values('Date')
    )
    monthly_avg['Covid'] = monthly_avg['Date'].between('2020-04-01', '2020-05-31')

    rural_urban = (
        df1.groupby(['Date', 'Area'])['Unemployment_Rate']
        .mean()
        .reset_index()
        .sort_values('Date')
    )

    state_avg = (
        df1.groupby('Region')['Unemployment_Rate']
        .mean()
        .reset_index()
        .sort_values('Unemployment_Rate', ascending=False)
        .rename(columns={'Region': 'State', 'Unemployment_Rate': 'Avg_Rate'})
    )

    df1['Month_Year'] = df1['Date'].dt.strftime('%b %y')
    heatmap_data = df1.pivot_table(
        index='Region',
        columns='Month_Year',
        values='Unemployment_Rate',
        aggfunc='mean'
    )
    month_order = df1.sort_values('Date')['Month_Year'].unique()
    heatmap_data = heatmap_data[[m for m in month_order if m in heatmap_data.columns]]

    covid_monthly = (
        df2.groupby('Date')[['Unemployment_Rate', 'Labour_Participation_Rate']]
        .mean()
        .reset_index()
        .sort_values('Date')
    )

    return monthly_avg, rural_urban, state_avg, heatmap_data, covid_monthly


def render_header(df1, df2):
    st.title('India Unemployment Dashboard')
    st.markdown(
        'Interactive dashboard for unemployment trends in India, built from national and Covid-era datasets.'
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Dataset 1 rows', f'{len(df1):,}')
    col2.metric('Dataset 2 rows', f'{len(df2):,}')
    col3.metric('Distinct states', f'{df1["Region"].nunique():,}')
    col4.metric('Date range', f'{df1["Date"].min().date()} → {df1["Date"].max().date()}')

    st.divider()


def monthly_trend_chart(monthly_avg):
    fig = px.line(
        monthly_avg,
        x='Date', y='Unemployment_Rate',
        color='Covid',
        color_discrete_map={True: COLORS['danger'], False: COLORS['primary']},
        markers=True,
        title='Monthly Average Unemployment Rate',
        labels={'Unemployment_Rate': 'Unemployment Rate (%)', 'Covid': 'Covid period'},
    )
    fig.add_vrect(
        x0='2020-03-25', x1='2020-06-01',
        fillcolor='red', opacity=0.12,
        annotation_text='Lockdown', annotation_position='top left'
    )
    fig.update_layout(
        hovermode='x unified',
        yaxis_tickformat='.1f',
        plot_bgcolor='white',
        paper_bgcolor='white',
    )
    st.plotly_chart(fig, use_container_width=True)


def rural_urban_chart(rural_urban):
    fig = px.line(
        rural_urban,
        x='Date', y='Unemployment_Rate',
        color='Area',
        color_discrete_map={'Rural': COLORS['success'], 'Urban': COLORS['purple']},
        markers=True,
        title='Rural vs Urban Unemployment Rate',
        labels={'Unemployment_Rate': 'Unemployment Rate (%)'},
    )
    fig.add_vrect(
        x0='2020-03-25', x1='2020-06-01',
        fillcolor='red', opacity=0.12,
        annotation_text='Lockdown', annotation_position='top left'
    )
    fig.update_layout(hovermode='x unified', plot_bgcolor='white', paper_bgcolor='white')
    st.plotly_chart(fig, use_container_width=True)


def state_average_chart(state_avg, selected_states=None):
    data = state_avg
    if selected_states:
        data = data[data['State'].isin(selected_states)]
    fig = px.bar(
        data.sort_values('Avg_Rate'),
        x='Avg_Rate', y='State',
        orientation='h',
        color='Avg_Rate',
        color_continuous_scale='RdYlGn_r',
        title='Average Unemployment Rate by State',
        labels={'Avg_Rate': 'Avg Unemployment Rate (%)'},
        text='Avg_Rate',
        height=700,
    )
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


def heatmap_chart(heatmap_data):
    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale='RdYlGn_r',
            colorbar=dict(title='Unemployment Rate (%)'),
            zmin=heatmap_data.values.min(),
            zmax=heatmap_data.values.max(),
        )
    )
    fig.update_layout(
        title='State × Month Unemployment Rate Heatmap',
        xaxis_nticks=20,
        plot_bgcolor='white',
        paper_bgcolor='white',
        yaxis=dict(autorange='reversed'),
        margin=dict(l=150, r=50, t=80, b=120),
    )
    st.plotly_chart(fig, use_container_width=True)


def covid_recovery_chart(covid_monthly):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=covid_monthly['Date'],
            y=covid_monthly['Unemployment_Rate'],
            name='Unemployment Rate',
            mode='lines+markers',
            marker=dict(color=COLORS['danger']),
            line=dict(color=COLORS['danger'], width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=covid_monthly['Date'],
            y=covid_monthly['Labour_Participation_Rate'],
            name='Labour Participation Rate',
            mode='lines+markers',
            marker=dict(color=COLORS['success']),
            line=dict(color=COLORS['success'], width=3, dash='dash'),
            yaxis='y2',
        )
    )
    fig.update_layout(
        title='Covid Recovery: Unemployment vs Labour Participation',
        xaxis=dict(title='Date'),
        yaxis=dict(title='Unemployment Rate (%)', tickformat='.1f'),
        yaxis2=dict(title='Labour Participation Rate (%)', overlaying='y', side='right', tickformat='.1f'),
        legend=dict(orientation='h', y=1.1, x=0.01),
        plot_bgcolor='white',
        paper_bgcolor='white',
    )
    st.plotly_chart(fig, use_container_width=True)


def data_explorer(df1, df2):
    st.subheader('Data Explorer')
    dataset = st.selectbox('Choose a dataset', ['Dataset 1: State-level', 'Dataset 2: Regional Covid period'])
    if '1' in dataset:
        data = df1.copy()
        data = data.sort_values('Date')
        state = st.multiselect('Filter by state', options=sorted(data['Region'].unique()), max_selections=5)
        if state:
            data = data[data['Region'].isin(state)]
    else:
        data = df2.copy()
        data = data.sort_values('Date')
        area = st.multiselect('Filter by area', options=sorted(data['Area'].unique()), max_selections=2)
        if area:
            data = data[data['Area'].isin(area)]

    st.dataframe(data.reset_index(drop=True).head(200))
    csv = data.to_csv(index=False).encode('utf-8')
    st.download_button('Download filtered data as CSV', csv, 'unemployment_data.csv', 'text/csv')


def main():
    st.set_page_config(page_title='India Unemployment Dashboard', layout='wide', page_icon='📈')
    df1, df2 = load_data()
    monthly_avg, rural_urban, state_avg, heatmap_data, covid_monthly = get_metrics(df1, df2)

    render_header(df1, df2)

    section = st.sidebar.radio(
        'Dashboard views',
        [
            'Overview',
            'Monthly Trend',
            'Rural vs Urban',
            'State Average',
            'State Heatmap',
            'Covid Recovery',
            'Data Explorer',
        ],
        index=0,
    )

    if section == 'Overview':
        st.header('Overview')
        st.markdown(
            'Explore national unemployment trends, Covid-era labour market recovery, and state-level performance.'
        )
        monthly_trend_chart(monthly_avg)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader('Top 10 highest unemployment states')
            st.table(state_avg.head(10).assign(Avg_Rate=lambda d: d['Avg_Rate'].round(2)))
        with col2:
            st.subheader('Latest national monthly average')
            latest = monthly_avg.iloc[-1]
            st.metric('Latest measured rate', f"{latest['Unemployment_Rate']:.2f}%", '')
            st.write('Covid period highlighted in red markers below.')

    elif section == 'Monthly Trend':
        st.header('Monthly National Unemployment Trend')
        monthly_trend_chart(monthly_avg)
        st.markdown(
            'This chart shows the national average unemployment rate over time. The lockdown period is highlighted for context.'
        )

    elif section == 'Rural vs Urban':
        st.header('Rural vs Urban Unemployment')
        rural_urban_chart(rural_urban)
        st.markdown('Compare how rural and urban unemployment rates evolved across the same time period.')

    elif section == 'State Average':
        st.header('Average Unemployment by State')
        states = st.multiselect('Show specific states', options=sorted(state_avg['State']), max_selections=8)
        state_average_chart(state_avg, selected_states=states if states else None)
        st.markdown('Filter by states to compare average unemployment rates side-by-side.')

    elif section == 'State Heatmap':
        st.header('State × Month Heatmap')
        heatmap_chart(heatmap_data)
        st.markdown('Heatmap reveals which states were hardest hit and when across the full dataset.')

    elif section == 'Covid Recovery':
        st.header('Covid-era Recovery')
        covid_recovery_chart(covid_monthly)
        st.markdown('Shows the relationship between unemployment and labour participation during the Covid period.')

    elif section == 'Data Explorer':
        data_explorer(df1, df2)


if __name__ == '__main__':
    main()
