from flask import Flask,jsonify,request,render_template
import pandas as pd
import pickle

app=Flask(__name__)

def get_cleaned_data(form_data):
    gestation=float(form_data['gestation'])
    parity=int(form_data['parity'])
    age = float(form_data['age'])
    height = float(form_data['height'])
    weight = float(form_data['weight'])
    smoke = float(form_data['smoke'])
    
    cleaned_data={"gestation":[gestation],
                  "parity":[parity],
                  "age":[age],
                  "height":[height],
                  "weight":[weight],
                  "smoke":[smoke]
                  }
    
    return cleaned_data    
    


#Home page
@app.route('/', methods=['GET'])
def home():
    return render_template("index.html")


## Define Endpoint
@app.route('/predict',methods=['POST'])
def get_preiction():
    #get data from user
    baby_data_form=request.form
    
    #Clean data
    baby_data_cleaned=get_cleaned_data(baby_data_form)
    
    
    #Convert into Dataframe
    baby_data_df=pd.DataFrame(baby_data_cleaned)
    
    
    #load machine learning trained model
    with open("model/model.pkl",'rb') as obj:
        model=pickle.load(obj)
        
        
    ##make prediction on user Data
    prediction=model.predict(baby_data_df)
    prediction=round(float(prediction[0]),2)
    
    response={"prediction":prediction}
    
    
    return render_template("index.html",prediction=prediction)


if __name__=="__main__":
    app.run(debug=True)


