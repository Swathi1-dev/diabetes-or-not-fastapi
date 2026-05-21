import pandas as pd 
import numpy as np
import logging,os 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score,confusion_matrix
import pickle

#activating dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    handlers=[logging.FileHandler(os.getenv("log_path")), logging.StreamHandler()])




logging.info("loading the data")

data=pd.read_csv(os.getenv("dataset_path"))
logging.info("Data loading successfully")

target_col=os.getenv("target")
x=data.drop(target_col,axis=1)
y=data[target_col]
logging.info("Successfully splitted the data into x an y")


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=float(os.getenv("test_size")),random_state=int(os.getenv("random_state")))
logging.info("Successfully splitted the data into train and test")

model=LogisticRegression()



model.fit(x_train,y_train)

logging.info("Model trained successffully")

logging.info("Evaluating")

pred=model.predict(x_test)

print("Accuracy score",accuracy_score(y_test,pred))
print("Confusion metrics",confusion_matrix(y_test,pred))


    
logging.info("Accuracy score",accuracy_score(y_test,pred))
logging.info("Confusion metrics",confusion_matrix(y_test,pred))

logging.info("Evaluated")

#loading the model
model_path=os.getenv("model_pth")
with open(model_path,"wb")as f:
    pickle.dump(model,f)
logging.info("Model saved")
    
    
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
logging.info("Model loaded")


