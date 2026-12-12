# TODO: Import necessary libraries
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition  import PCA
from scipy.signal import convolve2d
##########################################
## Data loading and first visualisation
##########################################

# Load the handwritten digits dataset
digits =load_digits()
# Visualize some images
i=0
while(i<4):
    plt.subplot(2,2,i+1) #l'index commance par 1
    plt.imshow(digits.images[i],cmap='gray_r')
    plt.title(f"numero:{digits.target[i]}")
    i=i+1
plt.show()

# Display at least one random sample par class (some repetitions of class... oh well)
def plot_multi(data, y):
    '''Plots 16 digits'''
    nplots = 16
    nb_classes = len(np.unique(y))
    cur_class = 0
    fig = plt.figure(figsize=(15,15))
    for j in range(nplots):
        plt.subplot(4,4,j+1)
        to_display_idx = np.random.choice(np.where(y == cur_class)[0])
        plt.imshow(data[to_display_idx].reshape((8,8)), cmap='binary')
        plt.title(cur_class)
        plt.axis('off')
        cur_class = (cur_class + 1) % nb_classes
    plt.show()


plot_multi(digits.data, digits.target)

##########################################
## Data exploration and first analysis
##########################################

def get_statistics_text(targets):
    # TODO: Write your code here, returning at least the following useful infos:
    # * Label names
    # * Number of elements per class
    label,nb_of_element= np.unique(targets,return_counts=True)

    return np.column_stack((label,nb_of_element))

# TODO: Call the previous function and generate graphs and prints for exploring and visualising the database
C=get_statistics_text(digits.target)
##########################################
## Start data preprocessing
##########################################

# Access the whole dataset as a matrix where each row is an individual (an image in our case) 
# and each column is a feature (a pixel intensity in our case)
## X = [
#  [Pixel1, Pixel2, ..., Pixel64],  # Image 1 as a row
#  [Pixel1, Pixel2, ..., Pixel64],  # Image 2 as a row
#  [Pixel1, Pixel2, ..., Pixel64],  # Image 3 as a row
#  [Pixel1, Pixel2, ..., Pixel64]   # Image 4 as a row
#]

# TODO: Create a feature matrix and a vector of labels
X = digits.data
y = digits.target

# Print dataset shape
print(f"Feature matrix shape: {X.shape}. Max value = {np.max(X)}, Min value = {np.min(X)}, Mean value = {np.mean(X)}")
print(f"Labels shape: {y.shape}")


# TODO: Normalize pixel values to range [0,1]
F = (X-np.min(X))/(np.max(X)-np.min(X))  # Feature matrix after scaling

# Print matrix shape
print(f"Feature matrix F shape: {F.shape}. Max value = {np.max(F)}, Min value = {np.min(F)}, Mean value = {np.mean(F)}")

##########################################
## Dimensionality reduction
##########################################


### just an example to test, for various number of PCs
sample_index = 0
original_image = F[sample_index].reshape(8, 8)  # Reshape back to 8×8 for visualization

# TODO: Using the specific sample above, iterate the following:
 #* Generate a PCA model with a certain value of principal components
scaler=StandardScaler()
original_image_std= scaler.fit_transform(original_image)
cov_matrix = np.cov(original_image_std, rowvar=False) #on considere nos colonnes comme variables
valeur_p,vecteur_p=np.linalg.eig(cov_matrix) #vecteur et valeur propre de la matrice
ind_valeur_p=np.argsort(valeur_p)[::-1] #indice des valeur absolue trier par ordre decroissant
vecteur_p=vecteur_p[:,ind_valeur_p]#vecteur propres par ordre decroissant
W=vecteur_p[:,:2]#on selectionne les 2 premiers vecteur (avec les valeurs propres les plus grandes)
# * Compute the approximation of the sample with this PCA model
image_approx=original_image_std@W
# * Reconstruct a 64 dimensional vector from the reduced dimensional PCA space
image_reconst=image_approx@W.T
#decentralisation
image_reconst=image_reconst*scaler.scale_+scaler.mean_
image_reconst=image_reconst.flatten() #equivalent a reshape 1,64
# * Reshape the resulting approximation as an 8x8 matrix
# * Quantify the error in the approximation
error=np.sum(np.abs(original_image.flatten()-image_reconst))
# Finally: plot the original image and the 15 approximation on a 4x4 subfigure
plt.figure(figsize=(12, 12))
for i in range (0,16):
    plt.subplot(4,4,i+1)
    if i==0:
        plt.imshow(original_image,cmap="binary")
        plt.title("original")
    elif 1<=i<=8: #on considere les colonnes comme les variables 
        pca=PCA(n_components=i)
        image_approx=pca.fit_transform(original_image_std)
        image_reconst=pca.inverse_transform(image_approx)
        image_reconst=scaler.inverse_transform(image_reconst)
        error = np.sum(np.abs(original_image.flatten() - image_reconst.flatten()))
        plt.imshow(image_reconst,cmap="binary")
        plt.title(f"approximation de dimension :{i}\nerr: {error:.2f}")
    else: #on considere les lignes comme des variables
        pca=PCA(n_components=i-8)
        image_approx=pca.fit_transform(original_image_std.T)
        image_reconst=pca.inverse_transform(image_approx)
        image_reconst=scaler.inverse_transform(image_reconst)
        image_reconst=image_reconst.T
        error = np.sum(np.abs(original_image.flatten() - image_reconst.flatten()))
        plt.imshow(image_reconst,cmap='binary')
        plt.title(f"approximation de dimension :{i}\nerr: {error:.2f}\n rows")
plt.show()
### TODO: Expolore the explanined variance of PCA and plot 
#l'explained PCA nous dit combient de variance chaque axes contient par rapport a la variance totale
#soit le % d'information de l'image contenu dans un axe.
scaler=StandardScaler()
original_image_std= scaler.fit_transform(original_image)
cov_matrix = np.cov(original_image_std, rowvar=False) #on considere nos colonnes comme variables
valeur_p,vecteur_p=np.linalg.eig(cov_matrix) #vecteur et valeur propre de la matrice
ind_valeur_p=np.argsort(valeur_p)[::-1] #indice des valeur absolue trier par ordre decroissant
vecteur_p=vecteur_p[:,ind_valeur_p]#vecteur propres par ordre decroissant
PCA_explained=(valeur_p[ind_valeur_p]/sum(valeur_p))*100 #calcule le PCA_explained de chaque vecteur
nom=[]
for i in range(len(PCA_explained)):
    nom.append(f"vecteur{i}:\n{vecteur_p[i]}")
plt.bar(nom,PCA_explained)
plt.title("PCA_explained de chaque vecteur propres")
plt.ylabel("PCA explained")
plt.xlabel("vecteur_propres")
plt.show()

W=vecteur_p[:,:2]#on selectionne les 2 premiers vecteur (avec les valeurs propres les plus grandes)
print("PCA_explained de W =",PCA_explained[0]+PCA_explained[1])
## TODO: Display the whole database in 2D: 
scaler=StandardScaler()
F_std=scaler.fit_transform(F)
pca=PCA(n_components=2)
F_projeter=pca.fit_transform(F_std)
plt.scatter(F_projeter[:,0],F_projeter[:,1],c=y) #c=y associe une couleur a chaque classe
plt.xlabel("vecteur 1")
plt.ylabel("vecteur 2")
plt.show()


### TODO: Create a 20 dimensional PCA-based feature matrix
scaler=StandardScaler()
F_std=scaler.fit_transform(F)
pca=PCA(n_components=20)
F_pca =pca.fit_transform(F_std)

# Print reduced feature matrix shape
print(f"Feature matrix F_pca shape: {F_pca.shape}")


##########################################
## Feature engineering
##########################################
### # Function to extract zone-based features
###  Zone-Based Partitioning is a feature extraction method
### that helps break down an image into smaller meaningful regions to analyze specific patterns.
def extract_zone_features(images):
    '''Break down an 8x8 image in 3 zones: row 1-3, 4-5, and 6-8'''
    # TODO: Fill in code
    F_features=[]
    for i in range(len(images)):
        zones=[np.mean(images[i][0:3,:].flatten()),np.mean(images[i][3:5,:].flatten()),np.mean(images[i][5:8,:].flatten())] #on calcule la moyenne de chaque zone
        F_features.append(zones)
    return np.array(F_features)

# Apply zone-based feature extraction
F_images=digits.images
F_zones = extract_zone_features(F_images)

# Print extracted feature shape
print(f"Feature matrix F_zones shape: {F_zones.shape}")


### Edge detection features
#cette parti consiste a appliquer un filtre W sur chaque zones definies de mon image
#elle me donne une caracteristique de la zone (autre que la moyenne que j'ai fait precedament)
#je vais prendre le w du cours qui compare le haut et le bas et donc la difference verticale.
## TODO: Get used to the Sobel filter by applying it to an image and displaying both the original image 
# and the result of applying the Sobel filter side by side
#manuellement:
#probleme la taille de nos zone n'est pas la meme
W_1_3=np.array([[-1,-1,-1,-1,-1,-1,-1,-1],[0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1]])
W_2=np.array([[-1,-1,-1,-1,-1,-1,-1,-1],[1,1,1,1,1,1,1,1]])
F_W=[W_1_3*original_image[0:3,:],W_2*original_image[3:5,:],W_1_3*original_image[5:8,:]]
F_W = np.vstack(F_W) #converti la liste F_W en matrice 8*8
F_edges_feature=[np.sum(W_1_3*original_image[0:3,:]),np.sum(W_2*original_image[3:5,:]),np.sum(W_1_3*original_image[5:8,:])] #je fais la somme des matrice obtenue apres avoir applique le filtre
plt.subplot(1,2,1)
plt.imshow(original_image)
plt.title("image_originale")
plt.subplot(1,2,2)
plt.imshow(F_W)
plt.title("image_originale_filtre")
plt.show()




# TODO: Compute the average edge intensity for each image and return it as an n by 1 array
#ok je vais utiliser un W de dimension 3*3 pour detecter les fluctuation locale 
#je vais utiliser la fontion convolve2D qui fa apliquer mon filtre sur toute l'image sans determiner de zone 
#je vais utiliser un W verticale (detecte les fluctuation verticale)
W=np.array([[-1,-1,-1],[0,0,0],[1,1,1]])
F_edges=[]
for img in F_images:
    image_filtree=convolve2d(img,W,mode='same') #mode same pour que la fonction s'occupe des dimension de W
    F_edges.append(np.mean(image_filtree))
F_edges=np.array(F_edges).reshape(-1,1) #reshape(-1,1) pour avoir un vecteur colonne


# Print feature shape after edge extraction
print(f"Feature matrix F_edges shape: {F_edges.shape}")

### connect all the features together

# TODO: Concatenate PCA, zone-based, and edge features
F_final = np.hstack((F_pca,F_zones,F_edges)) #concatene les matrice par leur colonnes

# TODO: Normalize final features #ici je sais pas si je dois normaliser ou standardiser j'ai demander a chat il m'a dit de standardiser.
scaler_final=StandardScaler()
F_final = scaler_final.fit_transform(F_final)

# Print final feature matrix shape
print(f"Final feature matrix F_final shape: {F_final.shape}")


