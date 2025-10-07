class DatasetLoader:
    def __init__(self, path):
        with open(path) as f:
            info = f.read()
            datapoints = info.split(';;')
            self.data = [[i.split(';')[0], int(i.split(';')[1]), int(i.split(';')[2])] for i in datapoints if (i != '')]
    
    def get_data(self):
        return self.data


if (__name__ == '__main__'):
    print(DatasetLoader('./opt-driver/tmp.csv').get_data())