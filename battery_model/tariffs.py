class Tariff:
    def __init__(self, name: str):
        self.name = name

    def import_price(self, timestamp):
        raise NotImplementedError

    def export_price(self, timestamp):
        raise NotImplementedError
