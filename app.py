from flask import Flask,request,jsonify
import pandas as pd
import pickle


app=Flask(__name__)


## Define endpoint
@app.route('/predict',methods=['POST'])
def get_prediction():
    #get data from user
    baby_data=request.get_json()
    
    baby_df=pd.DataFrame(baby_data)
    
    ## Load machine learning trained model
    with open("model/model.pkl",'rb') as obj:
        model=pickle.load(obj)
        
    ## prediction on the user Data
    prediction=model.predict(baby_df)
    prediction=round(float(prediction[0]),2)
    
    response={"prediction":prediction}
    
    return jsonify(response)
    
    
if __name__=="__main__":
    app.run(debug=True)  
    