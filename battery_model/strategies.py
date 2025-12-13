class Strategy:
    name: str

    def decide(self, *, soc_kwh, pv_kwh, load_kwh, timestamp):
        """
        Return desired battery power (kW):
          > 0 = charge
          < 0 = discharge
        """
        raise NotImplementedError
