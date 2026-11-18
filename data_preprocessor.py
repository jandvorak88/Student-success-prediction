class DataPreprocessor:
    def __init__(self, target_column):
        self.target_column = target_column

    def split_features_target(self, data):
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        return X,y