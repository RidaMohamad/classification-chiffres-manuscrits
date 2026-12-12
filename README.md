# Classification de chiffres manuscrits

Projet de machine learning (Polytech Nice Sophia) : reconnaître des chiffres manuscrits (0 à 9) à partir d'images 8×8 (base `load_digits` de scikit-learn).

## Méthode
- Réduction de dimension par ACP
- Création de variables : moyennes par zones de l'image, contours (filtre de Sobel)
- Pipeline scikit-learn et SVM optimisé par validation croisée (GridSearchCV)
- Comparaison des stratégies One-vs-One et One-vs-Rest
- Réseau de neurones simple (Keras)

## Résultats
- 98,6 % des images de test correctement classées (SVM, One-vs-One)
- One-vs-One : 45 classifieurs, 98,6 % ; One-vs-Rest : 10 classifieurs, 98,3 %

## Fichiers
- `day1 (1).py` : exploration des données et ACP
- `day2 (1).py` : variables, pipeline, SVM, validation croisée
- `day3 (1).py` : réseau de neurones
- `projet_machine_learning (1) (1).pdf` : rapport

## Auteurs
Georges Haykal, Mohamad Rida, Jasim Sali

Outils : Python, NumPy, Scikit-learn, TensorFlow, Keras
