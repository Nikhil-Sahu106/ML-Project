import os
import sys
from dataclasses import dataclass
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)

from src.logger import logging
from src.exception import CustomException

from src.utils import save_object
from src.utils import evaluate_models

@dataclass
class ModelTrainerConfig:
    trained_model_file_path=os.path.join('artifacts','model.pkl')   

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=ModelTrainerConfig()

    def initiate_model_trainer(self,train_array,test_array):

        try:
            logging.info('Splitting training and test input data')
            X_train,y_train,X_test,y_test=(
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )

            models={
                'Random Forest':RandomForestRegressor(),
                'Decision Tree':DecisionTreeRegressor(),
                'Gradient Boosting':GradientBoostingRegressor(),
                'K-Neighbors':KNeighborsRegressor(),
                'XGBRegressor':XGBRegressor(),
                'CatBoosting Regressor':CatBoostRegressor(verbose=False),
                'AdaBoost Regressor':AdaBoostRegressor()
            }

            model_report={}

            for i in range(len(models)):
                model=list(models.values())[i]
                model.fit(X_train,y_train)

                y_train_pred=model.predict(X_train)
                y_test_pred=model.predict(X_test)

                train_model_score=r2_score(y_train,y_train_pred)
                test_model_score=r2_score(y_test,y_test_pred)

                model_report[list(models.keys())[i]]={
                    'train_model_score':train_model_score,
                    'test_model_score':test_model_score
                }

                best_model_name = max(model_report,key=lambda x: model_report[x]['test_model_score'])

                best_model_score = model_report[best_model_name]['test_model_score']





                if best_model_score<0.6:
                    raise CustomException('No best model found')
                logging.info(f'Best model found on both training and testing dataset: {best_model_name} with r2 score: {best_model_score}')

                save_object(
                    file_path=self.model_trainer_config.trained_model_file_path,
                    obj=models[best_model_name]
                )

                predicted=model.predict(X_test)

                r2_square=r2_score(y_test,predicted)    


            return r2_square

        except Exception as e:
            raise CustomException(e,sys)