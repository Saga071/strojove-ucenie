import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import math

from data import load_iris, load_wine, load_mall, load_iris_with_labels, download_uci_datasets, normalize
from kmeans import kmeans, euclidean
from metrics import sse
from mlp import MLP, train_mlp
from mlp_utils import train_val_split

download_uci_datasets()

st.set_page_config(page_title="ML Projekt", layout="wide")

st.sidebar.title("⚙️ Ovládací panel")
choice = st.sidebar.radio("Vyberte algoritmus:", ["K-means (Zhlukovanie)", "MLP (Neurónová sieť)"])

st.sidebar.markdown("---")
st.sidebar.subheader("ℹ️ Informácie")
if choice == "K-means (Zhlukovanie)":
    st.sidebar.write("**K-means** hľadá optimálne stredy (centroidy).")
else:
    st.sidebar.write("**MLP sieť** rozpoznáva vzory pomocou spätnej propagácie.")

# --- SEKCIA K-MEANS ---
if choice == "K-means (Zhlukovanie)":
    st.title("📊 Zhlukovanie dát pomocou K-means")

    c1, c2 = st.columns([1, 2])

    with c1:
        st.subheader("Parametre")
        ds_name = st.selectbox("Dataset:", ["Iris", "Mall", "Wine"])
        k = st.slider("Počet zhlukov (k):", 2, 10, 3)
        use_norm = st.checkbox("Normalizovať dáta", value=False)
        run_km = st.button("Spustiť analýzu")

        st.markdown("---")
        st.subheader("🔮 Vlastný dopyt")
        user_x = st.number_input("X (napr. Sepal length / Income):", value=5.0)
        user_y = st.number_input("Y (napr. Sepal width / Score):", value=3.0)
        predict_km = st.button("Kam patrím?")

    if run_km or 'centroids' in st.session_state:
        if ds_name == "Iris": data = load_iris()
        elif ds_name == "Wine": data = load_wine()
        else: data = load_mall()

        if use_norm:
            data = normalize(data)

        clusters, centroids = kmeans(data, k)
        st.session_state['centroids'] = centroids
        st.session_state['use_norm'] = use_norm
        error = sse(clusters, centroids)

        with c2:
            st.metric("Miera efektívnosti (SSE)", f"{error:.2f}")
            fig, ax = plt.subplots()
            for i, cluster in enumerate(clusters):
                if cluster:
                    pts = np.array(cluster)
                    ax.scatter(pts[:, 0], pts[:, 1], label=f"Zhluk {i+1}")

            cents = np.array(centroids)
            ax.scatter(cents[:, 0], cents[:, 1], marker="x", s=200, c="black", label="Centroidy")

            if predict_km and 'centroids' in st.session_state:
                user_point = [user_x, user_y]
                dists = [euclidean(user_point, c[:2]) for c in st.session_state['centroids']]
                closest = dists.index(min(dists))
                ax.scatter(user_x, user_y, color='red', marker='*', s=300, label="Váš bod")
                st.info(f"Váš bod bol priradený k **Zhluku č. {closest + 1}**")

            ax.set_title(f"Vizualizácia: {ds_name}" + (" (normalizované)" if use_norm else ""))
            ax.legend()
            st.pyplot(fig)

# --- SEKCIA MLP ---
elif choice == "MLP (Neurónová sieť)":
    st.title("🧠 Klasifikácia pomocou MLP")

    c1, c2 = st.columns([1, 2])

    with c1:
        st.subheader("Parametre siete")
        ep = st.slider("Počet epoch:", 5, 200, 50)
        lr_val = st.select_slider("Rýchlosť učenia (LR):", [0.001, 0.01, 0.1, 0.5])
        hid = st.number_input("Neuróny v skrytej vrstve:", 2, 20, 8)
        run_mlp = st.button("Trénovať sieť")

        st.markdown("---")
        st.subheader("🧪 Otestovať vlastnú vzorku")
        v1 = st.number_input("Sepal Length", 0.0, 8.0, 5.1)
        v2 = st.number_input("Sepal Width", 0.0, 5.0, 3.5)
        v3 = st.number_input("Petal Length", 0.0, 7.0, 1.4)
        v4 = st.number_input("Petal Width", 0.0, 3.0, 0.2)
        test_custom = st.button("Klasifikovať")

    if run_mlp:
        X, y = load_iris_with_labels()
        X_train, y_train, X_val, y_val = train_val_split(X, y)
        model = MLP(input_size=4, hidden_size=hid, lr=lr_val)

        with st.spinner('Prebieha učenie...'):
            t_loss, v_loss, test_acc = train_mlp(model, X_train, y_train, X_val, y_val, epochs=ep)
        st.session_state['mlp_model'] = model

        with c2:
            st.success("Trénovanie dokončené!")

            col1, col2 = st.columns(2)
            col1.metric("Testovacia presnosť", f"{test_acc[-1]*100:.1f} %")
            col2.metric("Testovacia strata (MSE)", f"{v_loss[-1]:.4f}")

            fig, ax = plt.subplots()
            ax.plot(t_loss, label="Train loss")
            ax.plot(v_loss, label="Test loss")
            ax.set_xlabel("Epochy")
            ax.set_ylabel("MSE")
            ax.set_title("Priebeh učenia")
            ax.legend()
            st.pyplot(fig)

            fig2, ax2 = plt.subplots()
            ax2.plot(test_acc, label="Testovacia presnosť", color="green")
            ax2.set_xlabel("Epochy")
            ax2.set_ylabel("Presnosť")
            ax2.set_title("Testovacia presnosť")
            ax2.set_ylim(0, 1)
            ax2.legend()
            st.pyplot(fig2)

    if test_custom:
        if 'mlp_model' in st.session_state:
            res = st.session_state['mlp_model'].forward([v1, v2, v3, v4])
            druh = "Iris-setosa" if res >= 0.5 else "Iný druh"
            istota = res if res >= 0.5 else (1 - res)
            st.metric("Predpoveď", druh, f"{istota*100:.1f}% istota")
        else:
            st.error("Najprv musíte natrénovať sieť!")