import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# TODO: Load data and splits if necessary
digits =load_digits()
X,y = digits.data, digits.target
### TensorFlow is a powerful open-source deep learning framework developed by Google. 
## It enables building and training neural networks efficiently, 
##using optimized tensor computations. 
## It supports CPU, GPU, and TPU acceleration, making it ideal for complex AI models.

#Keras is a high-level neural network API that runs on top of TensorFlow. 
#It provides an easy-to-use interface for defining deep learning models without needing complex implementations.
#TensorFlow integrates Keras natively, making it ideal for rapid AI development.

#un reseau de neurone est composer de trois type de couches .
#on a la couches d'entree ou notre reseau va recevoir des donnees
#les couches cachees ou se deroule tout les calcule 
#la couche de sortie qui donne le resultat final 

#un reseau de neurone apprend en premierement en faisant des predictions , en comparant c'est prediction avec la bonne reponse 
#corrige avec un processus dit de retropropagation et repete .

#la retropropagation commence par le calcule de l'erreur , on remonte l'erreur a travers le reseau grace au theoreme de la derivee en chaine
#on modifie les poids (le poid represente l'influence d'une neurone sur sa neurone connecter)
#une neurone est comme une fonction sortie=(x×w)+b avec x l'entrer qui vient de la neurone precedente , w le poids de la neurone b un biais 
#et sortie ce que la neuronne va donner a la neurone suivante. et en retropropafation c'est le w qui est modifier.

#puisque l'entre de la neurone corspond a la fonction sortie de la neurone precedente alors on peut conciderer le reseau de neurone comme des 
#fonction chaines. or la derive de f(g(x))=f(g(x))'*g'(X) 
# soit L notre erreur , on cherche ca derive par rapport au poind , si cette derive est pos ou diminue le poids, si elle est neg donc on aug le poids
#par suite w_new=w-n*L' avec n taux d'apprentissage
#Erreur_cacher = err_suivante*poid*derive_locale.


# TODO: Create your first fully connected neural network with the following caracteristics:
# * 1 input layer
# * 1 hidden layer using 32 neurons
# * Input and hidden layers shall have relu activation functions
# * Output layer is activated with softmax
# * As input, we consider the pixels directly -- we'll look later into using engineered features
model = keras.Sequential([
    keras.layers.Dense(32,activation="relu",input_shape=(64,)),keras.layers.Dense(10,activation="softmax")
])# Use keras.Sequential

#ce model prend en entrer une image en forme de vecteur de 64 composantes. la premiere couche qui est une couche de 32 neurone toute connecter entre elle renvoi un vecteur 
#avec 32 composante , apres la deuxieme couche prend en rentrer un vecteur de 32 composante et renvoi un vecteur 10 avec les probabilite de chaque classe.

# TODO: Compile the model (setting parameters on how the model will learn from the data)
# Use adam optimizer, sparse categorical cross entropy as loss, and at least the accuracy as the metric

model.compile(
    optimizer='adam',#adapte le taux d'apprentissage pour chaque poid
    loss='sparse_categorical_crossentropy',#fonction de perte utiliser pour entrainer le model
    metrics=['accuracy'] # accurancy nb_de_bonne_pred/nb_de_l'echantillon
)

# TODO: Train the model and store training and validation history
history = model.fit(X,y,epochs=5,validation_split=0.2)




# Extract loss values
train_loss = history.history['loss'] #valeur du loss sur les training
val_loss = history.history['val_loss'] #valeur los sur les test

# Plot loss vs epochs
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(train_loss) + 1), train_loss, label='Training Loss', marker='o') #plot la valeur du trained loss par rapport a l'epochs
plt.plot(range(1, len(val_loss) + 1), val_loss, label='Validation Loss', marker='s')#plot la valeur du loss par rapport a l'epochs
plt.xlabel("Epochs")
plt.yscale("log")  # Apply log scale to the y-axis
plt.ylabel("Loss")
plt.title("Loss vs Epochs")
plt.legend()
plt.grid()
plt.show()

# Save the trained model
model.save("digit_classifier_model.keras")  # Native Keras format

# TODO: 
# For the remaining time of the class, find a way to combine preprocessing + learning algorithm to achieve the best possible scores.
# Your final tuned model should be written in the test script provided for us to test during the oral exam. 
# 
# Enjoy, and good luck!
