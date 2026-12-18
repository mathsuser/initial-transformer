import os
import torch
from pathlib import Path



class ResumableCheckpointManager:
    def __init__(
    self,
    model,
    optimizer,
    data_loader,
    sampling_generator,
    history,
    lr_schedule,
    device,
    checkpoint_dir,
    keep_last_k,
    bestmodel_checkpoint_manager,
    save_every=100,
):
        self.model = model
        self.optimizer = optimizer
        self.data_loader = data_loader
        self.sampling_generator = sampling_generator
        self.history = history
        self.lr_schedule = lr_schedule
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.keep_last_k = keep_last_k
        self.save_every = save_every
        self.bestmodel_checkpoint_manager = bestmodel_checkpoint_manager


    def extract_state(self, step):
        # 
        if self.device == "cuda":
            device_state = torch.cuda.get_rng_state()
        elif self.device == "mps":
            device_state = torch.mps.get_rng_state()
        else:
            device_state = None

        training_state = {
            'step': step,
            'device': self.device,
            'model_state_dict': self.model.state_dict(), # extract model params
            'optimizer_state_dict': self.optimizer.state_dict(), # extract optimizer state
            'data_loader_state': self.data_loader.state_dict(), # extract data loader state - must be a StatefulDataLoader
            'sampling_state': self.sampling_generator.get_state(), # extract sampling generator state
            'history': self.history, 
            'lr_schedule': self.lr_schedule,
            'device_rng_state': device_state,
            'cpu_rng_state': torch.get_rng_state(),
            'bestmodel_val_loss': self.bestmodel_checkpoint_manager.best_val_loss,
            'bestmodel_checkpoint_path': str(self.bestmodel_checkpoint_manager.best_checkpoint_path) if self.bestmodel_checkpoint_manager.best_checkpoint_path is not None else None
            }
        return training_state

    def save_checkpoint(self, step):
        if step % self.save_every == 0:
            checkpoint_dir = Path(self.checkpoint_dir)
            checkpoint_path = os.path.join(checkpoint_dir, f'resumable_checkpoint_step_{step}.pt')
            checkpoint_temp_path = os.path.join(checkpoint_dir, f'resumable_checkpoint_temp_step_{step}.pt')
            training_state = self.extract_state(step)
            try: 
                torch.save(training_state, checkpoint_temp_path)
                os.replace(checkpoint_temp_path, checkpoint_path)
                
            except Exception as e:
                raise RuntimeError(f"Failed to save checkpoint at {checkpoint_path}") from e

            
            # Retention policy(keep the last k)
            available_checkpoints = checkpoint_dir.glob("resumable_checkpoint_step_*.pt")
            checkpoints = sorted(
                available_checkpoints,
                key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
                reverse=True,
            )
            for path in checkpoints[self.keep_last_k:]:
                os.remove(path)

    def load_checkpoint(self, checkpoint_file):
        restored_training_state = torch.load(checkpoint_file, map_location="cpu",weights_only=True)
        
        # Validate checkpoint state consistency
        restored_history = restored_training_state['history']
        restored_step = restored_training_state['step']
        if len(restored_history['train_loss']) != restored_step or len(restored_history['train_tokens_seen']) != restored_step:
            raise ValueError("Inconsistent checkpoint state.")
       
        # Validate device and lr_schedule compatibility:
        if self.device != restored_training_state['device']:
            raise ValueError("Device configuration mismatch.")
        
        restored_schedule = restored_training_state['lr_schedule']
        if self.lr_schedule is not None and restored_schedule is not None:
            self.lr_schedule.clear()
            self.lr_schedule.update(restored_schedule)

        elif self.lr_schedule is None and restored_schedule is None:
            pass

        else:
            raise ValueError("LR schedule configuration mismatch.")


        

        self.model.load_state_dict(restored_training_state['model_state_dict'])
        self.optimizer.load_state_dict(restored_training_state['optimizer_state_dict'])
        self.sampling_generator.set_state(restored_training_state['sampling_state'])
        self.data_loader.load_state_dict(restored_training_state['data_loader_state'])


        self.history.clear()
        self.history.update(restored_training_state['history'])

        if self.device == "cuda":
            torch.cuda.set_rng_state(restored_training_state['device_rng_state'])
        elif self.device == "mps":
            torch.mps.set_rng_state(restored_training_state['device_rng_state'])

        
        torch.set_rng_state(restored_training_state['cpu_rng_state'])
        self.bestmodel_checkpoint_manager.best_val_loss = restored_training_state['bestmodel_val_loss']
        self.bestmodel_checkpoint_manager.best_checkpoint_path = restored_training_state['bestmodel_checkpoint_path']
        next_step = restored_step + 1
        return next_step



            






class BestModelCheckpointingManager:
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
            # if self.best_checkpoint_path is not None:
            #    os.remove(self.best_checkpoint_path)  # Remove previous best checkpoint
            self.best_checkpoint_path = checkpoint_path


# TODO: Implement dependency-aware checkpoint retention.
# Delete historical best-model checkpoints only when they
# are neither referenced by any retained resumable checkpoint
# nor designated as the current best-model checkpoint.