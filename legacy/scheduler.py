class Scheduler:
    def __init__(self, start_epoch, end_epoch, start_value, end_value):
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.start_value = start_value
        self.end_value = end_value

    def step(self, epoch):
        if epoch < self.start_epoch:
            return self.start_value
        elif epoch > self.end_epoch:
            return self.end_value
        else:
            alpha = (epoch - self.start_epoch) / (self.end_epoch - self.start_epoch)
            return self.start_value + alpha * (self.end_value - self.start_value)