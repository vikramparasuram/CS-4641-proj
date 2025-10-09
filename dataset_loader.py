class DatasetLoader:
    def __init__(self, path, num_actions = 4):
        with open(path) as f:
            info = f.read()
            datapoints = info.split(';;')
            self.data = [[i.split(';')[0], int(i.split(';')[1])] for i in datapoints if (i != '')]
        self.num_actions = num_actions
    
    def get_data(self):
        out = []
        for inpt, tgt in self.data:
            ohe = []
            for i in range(self.num_actions):
                if (i == tgt):
                    ohe.append(1)
                else:
                    ohe.append(0)
            out.append((inpt, ohe))
        return out


if (__name__ == '__main__'):
    print(DatasetLoader('./opt-driver/tmp.csv').get_data())