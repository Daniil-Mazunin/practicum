import joblib
import pandas as pd
import streamlit as st

# 1. Загрузка модели и препроцессоров
data = joblib.load('artifacts/module_b/best_model.joblib')
metrics = pd.read_csv('artifacts/module_b/model_metrics.csv')

sensor_cols = ['lw_x', 'lw_y', 'lw_z', 'lh_x', 'lh_y', 'lh_z',
               'la_x', 'la_y', 'la_z', 'ra_x', 'ra_y', 'ra_z']
num_cols = sensor_cols + ['age', 'height_in', 'weight_lbs', 'right_handed']
ohe_cols = list(data['ohe'].get_feature_names_out(['race']))
X_cols = num_cols + ['gender_male'] + ohe_cols

# 2. Меню с двумя страницами
page = st.sidebar.radio('Меню:', ['О данных и модели', 'Прогноз активности'])

# ---------- СТРАНИЦА 1: информация ----------
if page == 'О данных и модели':
    st.title('Профиль активности')
    st.write('Классификация активности человека по данным 3-осевых акселерометров ActiGraph GT3X+.')

    best = metrics.iloc[0]
    st.write(f"**Модель:** {best['Модель']}")
    st.write(f"**Accuracy:** {best['Test Accuracy']:.3f} | **F1_w:** {best['Test F1_w']:.3f} | **ROC-AUC:** {best['ROC-AUC OvR']:.3f}")
    st.write('**Классы:**', ', '.join(data['model'].classes_))
    st.caption('Признаки time_s и subj_id не подаются в модель; класс ascending stairs исключён.')

# ---------- СТРАНИЦА 2: прогноз ----------
else:
    st.title('Прогноз профиля активности')
    file = st.file_uploader('Загрузите CSV-файл:', type=['csv'])

    if file is not None:
        df = pd.read_csv(file, sep=None, engine='python')
        st.dataframe(df.head(5))

        # Предобработка (та же, что в модуле A/B)
        X = df.copy()
        for col in ['height_in', 'weight_lbs']:
            X[col] = X[col].fillna(X.groupby('subj_id')[col].transform('first'))
        X[sensor_cols] = data['imputer'].transform(X[sensor_cols])
        X['gender_male'] = (X['gender'] == 'male').astype(int)
        race_ohe = pd.DataFrame(data['ohe'].transform(X[['race']]), columns=ohe_cols, index=X.index)
        X = pd.concat([X, race_ohe], axis=1)[X_cols]
        X[num_cols] = data['scaler'].transform(X[num_cols])

        # Предсказание и таблица результата (subj_id, predict)
        result = pd.DataFrame({
            'subj_id': df['subj_id'],
            'predict': data['model'].predict(X),
        })

        st.subheader('Результат')
        st.dataframe(result.head(10))
        st.bar_chart(result['predict'].value_counts())

        st.download_button('Скачать CSV', result.to_csv(index=False), 'prediction.csv', 'text/csv')
