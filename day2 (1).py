# Split the data 
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, KFold
from sklearn.multiclass import  OneVsOneClassifier,OneVsRestClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt
# Load processed feature matrix and labels
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from skimage.filters import sobel
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn import metrics

import time

# TODO: Add any util functions you may have from the previous script
def get_statistics_text(targets):
    # TODO: Write your code here, returning at least the following useful infos:
    # * Label names
    # * Number of elements per class
    label,nb_of_element= np.unique(targets,return_counts=True)

    return np.column_stack((label,nb_of_element))

# TODO: Load the raw data
digits =load_digits()
X,y = digits.data, digits.target

#####
#In machine learning, we must train the model on one subset of data and test it on another.
#This prevents the model from memorizing the data and instead helps it generalize to unseen examples.
#The dataset is typically divided into:
#Training set → Used for model learning.
#Testing set → Used for evaluating model accuracy.
# The training set is also split as a training set and validation set for hyper-parameter tunning. This is done later
#
# Split dataset into training & testing sets


##########################################
## Train/test split and distributions
##########################################


# 1- Split dataset into training & testing sets
# TODO: FILL OUT THE CORRECT SPLITTING HERE
#on cherche a divisee notre data_set en 80% pour entrainement et 20% en test
#n=X.shape[0] #nb d'observation 
#X_train, X_test, y_train, y_test = X[0:-int(n*0.2),:], X[-int(n*0.2):,:], y[0:-int(n*0.2)], y[-int(n*0.2):]
X_train, X_test, y_train, y_test =train_test_split(X,y,test_size=0.2,shuffle=True, random_state=42) #42 pour le seed du split comme ca on a le meme seed , et shuffle=True pour melanger notre base de donnee avant le split

### If you want, you could save the data, this would be a good way to test your final script in the same evaluation mode as what we will be doing
np.save("X_train.npy", X_train)
np.save("test_data.npy", X_test)
np.save("y_train.npy", y_train)
np.save("test_label.npy", y_test)
####

# TODO: Print dataset split summary...
print("taille du data_set :",X.shape[0])
print("taille des trains (80%):",X_train.shape[0])
print("taille des tests (20%):",X_test.shape[0])


# TODO: ... and plot graphs of the three distributions in a readable and useful manner (bar graph, either side by side, or with some transparancy)
dist=get_statistics_text(y)
dist_train=get_statistics_text(y_train)
dist_test=get_statistics_text(y_test)
plt.figure()
plt.bar(dist[:,0],dist[:,1],label="distribution totale",alpha=0.8,color='red')
plt.bar(dist_train[:,0],dist_train[:,1],label="distribution train",alpha=0.6,color='blue')
plt.bar(dist_test[:,0],dist_test[:,1],label="distribution test",alpha=0.6,color='green')
plt.xlabel("classe")
plt.ylabel("nombre")
plt.title("distribution du dataset,des train et des test")
plt.legend()
plt.show()


# TODO: (once the learning has started, and to be documented in your report) - Impact: Changing test_size affects model training & evaluation.

##########################################
## Prepare preprocessing pipeline
##########################################

# We are trying to combine some global features fitted from the training set
# together with some hand-computed features.
# 
# The PCA shall not be fitted using the test set. 
# The handmade features are computed independently from the PCA
# We therefore need to concatenate the PCA computed features with the zonal and 
# edge features. 
# This is done with the FeatureUnion class of sklearn and then combining everything in
# a Pipeline.
# 
# All elements included in the FeatureUnion and Pipeline shall have at the very least a
# .fit and .transform method. 
#
# Check this documentation to understand how to work with these things 
# https://scikit-learn.org/stable/auto_examples/compose/plot_feature_union.html#sphx-glr-auto-examples-compose-plot-feature-union-py

# Example of wrapper for adding a new feature to the feature matrix
from sklearn.base import BaseEstimator, TransformerMixin

#cette classe est equivalente a convolve2d() dans mon script1D
class EdgeInfoPreprocessing(BaseEstimator, TransformerMixin):
    '''A class used to compute an average Sobel estimator on the image
       This class can be used in conjunction of other feature engineering
       using Pipelines or FeatureUnion
    '''
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self # No fitting needed for this processing
    
    def transform(self, X):
        sobel_feature = np.array([np.mean(sobel(img.reshape((8,8)))) for img in X]).reshape(-1, 1)
        return sobel_feature

# TODO: Fill out the useful code for this class
#cette classe fait la partie zones engineering
class ZonalInfoPreprocessing(BaseEstimator, TransformerMixin):
    '''A class used to compute zone information on the image
       This class can be used in conjunction of other feature engineering
       using Pipelines or FeatureUnion

       TODO: Continue this work
    '''
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self # No fitting needed for this processing
    
    def transform(self, X):
        #meme chose que extract_zone_features() dans mon Script1
        #X est de la forme (n,64)
        X_features=[]
        for img in X:
            img=img.reshape(8,8)
            zones=[np.mean(img[0:3,:].flatten()),np.mean(img[3:5,:].flatten()),np.mean(img[5:8,:].flatten())] #on calcule la moyenne de chaque zone
            X_features.append(zones)
        return np.array(X_features)

# TODO: Create a single sklearn object handling the computation of all features in parallel
#pour faire tout les feature en parallele car on doit respecter :
# The handmade features are computed independently from the PCA
#on utilse alors featureUnion.
#on oublie pas que X(n,64)
all_features = FeatureUnion([('pca',PCA(n_components=15)),('zonal',ZonalInfoPreprocessing()),('sobel',EdgeInfoPreprocessing())])

F = all_features.fit(X_train,y).transform(X_train)
# Let's make sure we have the number of dimensions that we expect!
print("Nb features computed: ", F.shape[1]) #24 features c'est parfait

# Now combine everything in a Pipeline
# The clf variable is the one which plays the role of the learning algorithms
# The Pipeline simply allows to include the data preparation step into it, to 
# avoid forgetting a scaling, or a feature, or ...
# 
# TODO: Write your own pipeline, with a linear SVC classifier as the prediction
clf = Pipeline([('features',all_features),('scaler',StandardScaler()),('classifier', SVC(kernel='linear',gamma=0.1))])

#ok que fait notre pipeline . en gros notre pipeline effectue differente etapes step by step.
#en premierement on ajoute PCA+zones+Sobel a nos X_training , on standardise notre matrice
#puis on creer un model SVC qui va s'entrainer sur nos X_training et Y_training et predire X_test
#ce que SVC fait c'est que a l'aide des donnees d'entrainement il construit des lignes , ou des limites 
#qui sont le plus loin des point de differentes classes. c'est limite ont lui permettre de creer des espaces
#ou chaque espaces correspond a une classe. apres creation de ces espaces , il arrive apres a classe les X_test
#dans chaque espaces.

##########################################
## Premier entrainement d'un SVC
##########################################

# TODO: Train your model via the pipeline
clf.fit(X_train,y_train)
# TODO: Predict the outcome of the learned algorithm on the train set and then on the test set 
predict_test = clf.predict(X_test) #0.975
predict_train = clf.predict(X_train) #0.998

print("Accuracy of the SVC on the test set: ", sum(y_test==predict_test)/len(y_test))
print("Accuracy of the SVC on the train set: ", sum(y_train==predict_train)/len(y_train))

# TODO: Look at confusion matrices from sklearn.metrics and 
confusion_matrix = metrics.confusion_matrix(y_test, predict_test)
# 1. Display a print of it
print(confusion_matrix)
# 2. Display a nice figure of it
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = np.unique(y)) 
cm_display.plot()
plt.show()
# 3. Report on how you understand the results
#dans cette matrice on remarque que la plus part des classes on etait bien predit(il se trouve sur la diagonal)
#hors des diagonal on a majoritairement des 0 avec qlq 1 donc peut d'erreur 
#si on prend la classe 9 , on voit que la classe 9 a ete predit une fois comme 1 et 7 et 38 fois comme 9 par notre model.


# TODO: Work out the following questions (you may also use the score function from the classifier)
#print("\n Question: How does changing test_size influence accuracy?")
#sovent tros de training fait du overfitting 
#print("Try different values like 0.1, 0.3, etc., and compare results.\n")
accuracy_test=[0.97777,0.975,0.98148,0.98191,0.9677,0.965]
label_quest=['0.1','0.2','0.3','0.4','0.5','0.6']
plt.bar(label_quest,accuracy_test)
plt.ylim(min(accuracy_test)*0.99, max(accuracy_test)*1.01)
plt.show()
#accuracy for 0.2=0.975
#accuracy for 0.1=0.977777
#accuracy for 0.3=0.98148
#accuracy for 0.4=0.98191
#accuracy for 0.5=0.9677
#accuracy for 0.6=0.965

##########################################
## Hyper parameter tuning and CV
##########################################
# TODO: Change from the linear classifier to an rbf kernel
#en passant de linear a rbf , les limites de classes de notre model peuvent passer en complexe etre des courbes ect ..
clf = Pipeline([('features', all_features),('scaler', StandardScaler()),('classifier', SVC(kernel='rbf'))])
# TODO: List all interesting parameters you may want to adapt from your preprocessing and algorithm pipeline
#optimiser la dimension du pca 
#le nombre de zones a avoir dans notre zones engineering (peut pas car pas le temps de rendre notre ZonalInfoPreprocessing parametrable)
#quelle W est le plus efficace (peut pas car pas le temps de rendre notre EdgeInfoPreprocessing parametrable)
#changer des parametre dans SVC comme le gamma qui donne l'influance de chaque point sur les limittes construite , le kernel mais il est defini rbf , class_weight pas important dans ce projet 
# TODO: Create a dictionary with all the parameters to be adapted and the ranges to be tested
parametre={"features__pca__n_components":[5,10,15,25],"classifier__gamma":[0.001,0.01,0.1,0.25]}
#la cross validation entraine notre model sur plusieur jeu de donnee pour que notre model training ne depend pas de la disposition de notre base de donnee.
# TODO: Use a GridSearchCV on 5 folds to optimize the hyper parameters\
#les hyperparametre sont les parametre qu'on mets au debut du model comme la dimension du pca par exemple
grid_search = GridSearchCV(clf,parametre,cv=5) 
#grid_search test no hypermaretre sur 5 sous ensemble de notre training base puis moyenne tout et nous donne les meilleur hyperparametre
# TODO: fit the grid search CV and 
grid_search.fit(X_train, y_train)
# 1. Check the results
#0.1 gamma et 15 dimenesion pca
# 2. Update the original pipeline (or create a new one) with all the optimized hyper parameters
# 3. Retrain on the whol train set, and evaluate on the test set
# 4. Answer the questions below and report on your findings

#print(" K-Fold Cross-Validation Results:")
#print(f"- Best Cross-validation score: {grid_search.best_score_}") #accuracy validation 
#print(f"- Best parameters found: {grid_search.best_estimator_}") #best parameters
#####
#print("\n Question: What happens if we change K from 5 to 10?")
#on fait plus de training et on a moin de chance que le model depende de notre jeu de donnee . mais pas bien pour l'overfitting et le temps
#print("Test different K values and compare the accuracy variation.\n")
accuracy_test=[0.9784267843375781,0.9819033101045298,0.9853972416472419,0.9853947368421054,0.9860915492957748]
label_quest=['2','5','10','15','20']
plt.bar(label_quest,accuracy_test)
plt.ylim(min(accuracy_test)*0.99999, max(accuracy_test)*1.00001)
plt.xlabel("K")
plt.ylabel("accurency")
plt.show()
#K=2 0.9784267843375781
#K=5 0.9819033101045298
#K=10 0.9853972416472419
#K=15 0.9853947368421054
#K=20 0.9860915492957748


##########################################
## OvO and OvR
##########################################
# TODO: Using the best found classifier, analyse the impact of one vs one versus one vs all strategies
# Analyse in terms of time performance and accuracy
#de bose le model SVC est binaire et ne peut que classifier 2 classe
#les methode Ovo et OvR permette de rendre le model SVC multi dimensionnel 
#OVO a le meme principe que OVR (voir explication OVR en bas), mais au lieu de train 10 model on train des model pour chaque doublon de class
#ex model0,1 predit si c a (0 ou 1) emet un vote 0 ou 1
#la classe avec le plus de vote est celle predit
# Print OvO results
ovo_clf = OneVsOneClassifier(clf)
ovo_clf.fit(X_train,y_train) #pour garder tout les model entrainer
print(" One-vs-One (OvO) Classification:")
print(f"- Test score: {ovo_clf.score(X_test, y_test)}")
print(f"- Number of classifiers trained: {len(ovo_clf.get_params('classifier__estimators_'))}")
print("- Impact: Suitable for small datasets but increases complexity.")

print("\n Question: How does OvO compare to OvR in execution time?")
#ovo prend beaucoup plus de temps que OVR car il entraine plus de model.44vs10
print("Try timing both methods and analyzing efficiency.\n")
###################
# TODO:  One-vs-Rest (OvR) Classification
#la methode OVR consiste dans notre cas a creer et a entrainer 10 model , chaque model associe a une classe 
#ex: model1 (identifie la classe1 ou non (non la 2eme classe))
#lorsque une image a predire est donner , elle est donner au 10 model et le model avec un score de confiance le plus eleve est celui prit en compte 
#et donc l'estimation de l'image est la classe associer a ce model
#Le score de confiance = la distance a la limite , plus elle est grd plus c'est confiant.

# Print OvR results
ovr_clf = OneVsRestClassifier(clf)
ovr_clf.fit(X_train, y_train)
print(" One-vs-Rest (OvR) Classification:")
print(f"- Test score: {ovr_clf.score(X_test, y_test)}")
#print(f"- Number of classifiers trained: {len(ovr_clf.get_params('classifier__estimators_'))}")
print(f"- Number of classifiers trained (OvR): {len(ovr_clf.estimators_)}")
print("- Impact: Better for large datasets but less optimal for highly imbalanced data.")

print("\n Question: When would OvR be better than OvO?")
#quand on a beaucoups de classe .
print("Analyze different datasets and choose the best approach!\n")
########
start_time_ovo =time.time()
ovo_clf=OneVsOneClassifier(clf)
ovo_clf.fit(X_train, y_train)
ovo_duration =time.time() -start_time_ovo
ovo_score = ovo_clf.score(X_test, y_test)
print(" One-vs-One (OvO) Classification:")
print(f"- Test score: {ovo_clf.score(X_test, y_test)}")
print(f"- Number of classifiers trained: {len(ovo_clf.get_params('classifier__estimators_'))}")
print(f"Execution time: {ovo_duration:.2f} seconds")
#4.47 sec
start_time_ovr=time.time()
ovr_clf = OneVsRestClassifier(clf)
ovr_clf.fit(X_train,y_train)
ovr_duration= time.time() - start_time_ovr
ovr_score = ovr_clf.score(X_test, y_test)
print(" One-vs-Rest (OvR) Classification:")
print(f"- Test score: {ovr_clf.score(X_test, y_test)}")
#print(f"- Number of classifiers trained: {len(ovr_clf.get_params('classifier__estimators_'))}")
print(f"- Number of classifiers trained (OvR): {len(ovr_clf.estimators_)}")
print(f"Execution time: {ovr_duration:.2f} seconds")
#3.54sec
