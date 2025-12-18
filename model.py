"""Machine learning model for predictions."""
import logging
from typing import Tuple
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for prediction models."""
    
    @abstractmethod
    def predict(self, f1: float, f2: float) -> float:
        """Make a prediction based on input features."""
        pass
    
    def validate_input(self, f1: float, f2: float) -> Tuple[float, float]:
        """Validate and convert input features."""
        try:
            f1_float = float(f1)
            f2_float = float(f2)
            return f1_float, f2_float
        except (ValueError, TypeError) as e:
            logger.error(f"Invalid input types: f1={f1}, f2={f2}, error={e}")
            raise ValueError(f"Input features must be numeric: {e}")


class MLPModel(BaseModel):
    """2-layer MLP model for predictions."""
    
    def __init__(self, weight1: float = 0.75, weight2: float = 1.2):
        """
        Initialize MLP model with weights.
        
        Args:
            weight1: Weight for first feature
            weight2: Weight for second feature
        """
        self.weight1 = weight1
        self.weight2 = weight2
        logger.info(f"MLPModel initialized with weights: w1={weight1}, w2={weight2}")
    
    def predict(self, f1: float, f2: float) -> float:
        """
        Make prediction using weighted sum.
        
        Args:
            f1: First feature value
            f2: Second feature value
            
        Returns:
            Prediction result
            
        Raises:
            ValueError: If inputs cannot be converted to float
        """
        f1_val, f2_val = self.validate_input(f1, f2)
        result = (f1_val * self.weight1) + (f2_val * self.weight2)
        logger.debug(f"Prediction: f1={f1_val}, f2={f2_val} -> {result}")
        return result


class EnsembleModel(BaseModel):
    """Ensemble of multiple models for more robust predictions."""
    
    def __init__(self, models: list[BaseModel]):
        """
        Initialize ensemble with multiple models.
        
        Args:
            models: List of model instances
        """
        if not models:
            raise ValueError("Ensemble requires at least one model")
        self.models = models
        logger.info(f"EnsembleModel initialized with {len(models)} models")
    
    def predict(self, f1: float, f2: float) -> float:
        """Average predictions from all models."""
        f1_val, f2_val = self.validate_input(f1, f2)
        predictions = [model.predict(f1_val, f2_val) for model in self.models]
        result = sum(predictions) / len(predictions)
        logger.debug(f"Ensemble prediction: {predictions} -> {result}")
        return result