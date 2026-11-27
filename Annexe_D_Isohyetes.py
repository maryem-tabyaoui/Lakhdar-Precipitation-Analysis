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