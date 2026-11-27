# ============================================================
# ESTIMATION DE LA PRECIPITATION MOYENNE ANNUELLE DU BASSIN
# VERSANT DE LAKHDAR
# Code retranscrit des annexes du rapport (pages 6 a 9)
# ============================================================

# A ADAPTER : chemins vers les deux Shapefiles
contour_path = r"data/Contour_Lakhdar.shp"
stations_path = r"data/Stations_Lakhdar.shp"


# ------------------------------------------------------------
# ANNEXE A - CHARGEMENT ET VERIFICATION DES DONNEES
# ------------------------------------------------------------

import geopandas as gpd

contour = gpd.read_file(contour_path)
stations = gpd.read_file(stations_path)

print("CRS du contour :", contour.crs)
print("CRS des stations :", stations.crs)

print("\nNombre de polygones :", len(contour))
print("Nombre de stations :", len(stations))

print("\nColonnes des stations :")
print(stations.columns.tolist())

print("\nAttributs des stations :")
print(stations.head())


# ------------------------------------------------------------
# ANNEXE A - VISUALISATION DU BASSIN ET DES STATIONS
# ------------------------------------------------------------

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 9))

# Contour du bassin
contour.boundary.plot(ax=ax, color="black", linewidth=2)

stations.plot(
    ax=ax,
    color="red",
    markersize=50,
    zorder=3
)

for _, station in stations.iterrows():
    ax.annotate(
        station["Nom"],
        (station.geometry.x, station.geometry.y),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

ax.set_title("Bassin de Lakhdar et stations pluviométriques")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_aspect("equal")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# ANNEXE B - INTERPOLATION SPATIALE PAR LA METHODE IDW
# ------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from scipy.spatial import cKDTree
from shapely.geometry import Point

contour = gpd.read_file(contour_path)
stations = gpd.read_file(stations_path)

if contour.crs != stations.crs:
    raise ValueError("Les CRS du contour et des stations sont différents.")

candidats = [
    col for col in stations.columns
    if col.lower().startswith("pr")
    and col != stations.geometry.name
]

if not candidats:
    raise ValueError(
        f"Champ de précipitations introuvable : {stations.columns.tolist()}"
    )

champ_p = candidats[0]
print("Champ de précipitations utilisé :", repr(champ_p))

x = stations.geometry.x.to_numpy()
y = stations.geometry.y.to_numpy()
P = stations[champ_p].to_numpy(dtype=float)

if not np.all(np.isfinite(P)):
    raise ValueError("Certaines précipitations ne sont pas numériques.")

print("Nombre de stations :", len(stations))
print("Valeurs des précipitations (mm/an) :", P)

xmin, ymin, xmax, ymax = contour.total_bounds

pas = 500  # mètres

X, Y = np.meshgrid(
    np.arange(xmin, xmax + pas, pas),
    np.arange(ymin, ymax + pas, pas)
)

grille_points = np.column_stack((X.ravel(), Y.ravel()))
points_stations = np.column_stack((x, y))
puissance = 2

tree = cKDTree(points_stations)

distances, indices = tree.query(
    grille_points,
    k=len(P)
)

distances = np.maximum(distances, 1e-10)
poids = 1 / distances**puissance

P_grille = (
    np.sum(poids * P[indices], axis=1)
    / np.sum(poids, axis=1)
).reshape(X.shape)

polygone = contour.geometry.union_all()

masque = np.array([
    polygone.covers(Point(px, py))
    for px, py in grille_points
]).reshape(X.shape)

P_grille[~masque] = np.nan

print("\nInterpolation IDW terminée.")
print("Minimum :", round(float(np.nanmin(P_grille)), 2), "mm/an")
print("Maximum :", round(float(np.nanmax(P_grille)), 2), "mm/an")

# Carte IDW
fig, ax = plt.subplots(figsize=(10, 8))

image = ax.pcolormesh(
    X, Y, P_grille,
    shading="auto",
    cmap="viridis"
)

contour.boundary.plot(ax=ax, color="black", linewidth=1.5)
stations.plot(ax=ax, color="red", markersize=35, zorder=3)

for _, station in stations.iterrows():
    ax.annotate(
        station["Nom"],
        (station.geometry.x, station.geometry.y),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8
    )

fig.colorbar(image, ax=ax, label="Précipitations annuelles moyennes (mm/an)")
ax.set_title("Interpolation IDW des précipitations – Bassin de Lakhdar")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_aspect("equal")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# ANNEXE C - TRACE DES ISOHYETES
# ------------------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np

intervalle = 25

pmin = np.floor(np.nanmin(P_grille) / intervalle) * intervalle
pmax = np.ceil(np.nanmax(P_grille) / intervalle) * intervalle
niveaux = np.arange(pmin, pmax + intervalle, intervalle)

fig, ax = plt.subplots(figsize=(10, 8))

fond = ax.pcolormesh(
    X, Y, P_grille,
    shading="auto",
    cmap="viridis"
)

lignes = ax.contour(
    X, Y, P_grille,
    levels=niveaux,
    colors="black",
    linewidths=1
)

ax.clabel(lignes, inline=True, fontsize=9, fmt="%1.0f mm")

# Contour du bassin et stations
contour.boundary.plot(ax=ax, color="red", linewidth=2)
stations.plot(ax=ax, color="white", edgecolor="black", markersize=35, zorder=3)

for _, station in stations.iterrows():
    ax.annotate(
        station["Nom"],
        (station.geometry.x, station.geometry.y),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8
    )

fig.colorbar(fond, ax=ax, label="Précipitations annuelles moyennes (mm/an)")
ax.set_title("Isohyètes du bassin de Lakhdar – méthode IDW")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_aspect("equal")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# ANNEXE D - SUPERFICIES ENTRE ISOHYETES ET MOYENNE PONDEREE
# ------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import box

intervalle = 25
pas_surface = 100

bassin = contour.geometry.union_all()

pmin = np.floor(np.nanmin(P_grille) / intervalle) * intervalle
pmax = np.ceil(np.nanmax(P_grille) / intervalle) * intervalle
niveaux = np.arange(pmin, pmax + intervalle, intervalle)

print("Isohyètes utilisées (mm/an) :", niveaux)

surfaces = np.zeros(len(niveaux) - 1)

for j in range(len(Y)):
    for i in range(len(X[0])):

        valeur = P_grille[j, i]

        if not np.isfinite(valeur):
            continue

        cellule = box(
            X[j, i] - pas_surface / 2,
            Y[j, i] - pas_surface / 2,
            X[j, i] + pas_surface / 2,
            Y[j, i] + pas_surface / 2
        )

        aire = cellule.intersection(bassin).area

        if aire <= 0:
            continue

        k = np.searchsorted(niveaux, valeur, side="right") - 1

        if 0 <= k < len(surfaces):
            surfaces[k] += aire

resultats = []

for k in range(len(surfaces)):
    P_inf = niveaux[k]
    P_sup = niveaux[k + 1]
    P_zone = (P_inf + P_sup) / 2

    S_m2 = surfaces[k]
    S_km2 = S_m2 / 1_000_000

    if S_km2 > 0:
        resultats.append({
            "Intervalle (mm/an)": f"{P_inf:.0f}-{P_sup:.0f}",
            "P_zone (mm/an)": P_zone,
            "Surface (km²)": S_km2,
            "P_zone x Surface": P_zone * S_km2
        })

tableau_isohyetes = pd.DataFrame(resultats)
surface_totale = tableau_isohyetes["Surface (km²)"].sum()

P_moy_isohyetes = (
    tableau_isohyetes["P_zone x Surface"].sum()
    / surface_totale
)

print("\nTABLEAU DES SUPERFICIES ENTRE ISOHYETES")
display(tableau_isohyetes.round(3))

print("Surface totale prise en compte :",
      round(surface_totale, 3), "km²")

print("Surface réelle du bassin :",
      round(bassin.area / 1_000_000, 3), "km²")

print("\nPRECIPITATION MOYENNE PAR LA METHODE DES ISOHYETES :")
print(round(P_moy_isohyetes, 2), "mm/an")

plt.figure(figsize=(10, 5))

plt.bar(
    tableau_isohyetes["Intervalle (mm/an)"],
    tableau_isohyetes["Surface (km²)"]
)

plt.xlabel("Intervalle de précipitation (mm/an)")
plt.ylabel("Superficie (km²)")
plt.title("Superficies comprises entre les isohyètes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
