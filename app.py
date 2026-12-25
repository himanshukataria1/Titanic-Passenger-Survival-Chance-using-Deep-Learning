import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle

st.title('Passenger Survival Chance in the Titanic Journey')

pclass = st.slider('Enter the Passenger class for the user',1,3) ## 1 start 3 end both inclusive

sex = st.selectbox('Enter the Passenger Gender',['male','female'])

sibsp = st.slider('Enter the Passenger total number of Sibling and Spouse',1,8)

parch = st.slider('Enter the Passenger total number of Parents and Child',0,6)

fare = st.number_input('Enter the Fare of the passenger')

embarked = st.selectbox('Enter the Passenger Station from where they started the journey',['Qeenstown','Southampton','Chebourgh'])


data = pd.DataFrame([{'Pclass':pclass,'Sex':sex,'SibSp':sibsp,'Parch':parch,'Fare':fare,'Embarked':embarked}])

model = load_model('model.h5')

with open('label_encoder.pkl','rb') as file:
    label = pickle.load(file)


with open('one_hot_encoder.pkl','rb') as file:
    encoder = pickle.load(file)


with open('scale.pkl','rb') as file:
    scale = pickle.load(file)


data['Sex'] = label.transform(data['Sex'])

embarked = encoder.transform(data[['Embarked']])

embarked = pd.DataFrame(embarked, columns = encoder.get_feature_names_out())

data = pd.concat([data.iloc[:,:-1], embarked], axis = 1)

data[['Pclass','SibSp','Parch','Fare']] = scale.transform(data[['Pclass','SibSp','Parch','Fare']])

y = model.predict(data)

y = y[0][0]

def chance(y):
    if y > 0.5:
        return 'The Passenger will survive the journey'
    else:
        return "The Passenger won't survive the journey"

if st.button('Predict Survival Chance'):
    st.write('Probability for passenger survival chance',y)
    st.write(chance(y))