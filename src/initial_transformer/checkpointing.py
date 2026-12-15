import os
import torch


class CheckpointingManager:
    """"
    A class to manage checkpointing of the model and optimizer states during training. It handles saving the best model based on validation loss and saving the latest model at regular intervals.
    The retention approach is step specific filename: save the new checkpoint and remove the previous best after successful saving.
    """
    def __init__(self, model, optimizer, checkpoint_dir):
        self.model = model
        self.optimizer = optimizer
        self.checkpoint_dir = checkpoint_dir
        self.best_val_loss = float('inf')
        self.best_checkpoint_path = None


    def save_checkpoint(self, step, val_loss):
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_step_{step}.pt')
        # Update best model if current validation loss is lower
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save({
                        'step': step,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_loss': val_loss,
                    }, checkpoint_path)
            if self.best_checkpoint_path is not None:
                os.remove(self.best_checkpoint_path)  # Remove previous best checkpoint
            self.best_checkpoint_path = checkpoint_path        
        

        