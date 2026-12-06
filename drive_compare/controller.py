"""Original optimizer import path for the frozen MPPI modules."""
if __package__:
    from .controllers.mppi import MPPIConfig, MPPIController, rectangle_gap, wrap
else:
    from controllers.mppi import MPPIConfig, MPPIController, rectangle_gap, wrap
