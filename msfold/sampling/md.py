"""
WT-MD functions
"""
import torch


class MDBias():
    """
    Store all MD biasing stuff

    bias_potnetilas (V_k)
    
    sample centers (centers of deposited gaussian hills - CV space of all samples)
    heights (well tempered heights)
    """
    def __init__(self, model, sigma, h, bias):
        self.sigma = sigma
        self.h = h
        self.bias = bias

        self.mlp = model # initilize this too

        self.centers = torch.tensor([])
        self.heights = torch.tensor([])

    def bias_potentials(self, structure_tokens,):
        """
        V_k, 
        K> N
        Args:
            samples: (N, 2) coordinates for N samples/steps
            centers: (k, 2) running total of past hill center coordinates
            heights: (k) running total of past hills tempered heights
        """
        samples = self.mlp(structure_tokens)

        d = (samples.unsqueeze(-2) - self.centers) / self.sigma # broadcast the sub, each past hill has a difference
        kernel = torch.exp(-0.5 * (d * d))

        return (self.heights*kernel).sum(dim=-1) # N,

    def tempered_height(self, v_k):
        """
        temper the hill height for each sample
        Args:
            v_k: (N) bias potential for each sample.
        """
        return self.h* torch.exp(-v_k /(self.bias -1))


    def deposit_hills(self, structure_tokens,):
        """
        update the hill for every buffered sample. This can be called every thre steps  

        Update self.centers and self.heights

        Returns:
            v_k: bias potential for this deposit 

        Args:
            cv_samples: (N, 2) where N is the number of samples buffered since the last deposit
            centers: (K, 2) running count of cv coordinates
            heights: (K) running count of tempered heights
        """
        samples = self.mlp(structure_tokens)
        # for the first run (no bias yet, V = 0) the height will end up being h such that V_1 = b_0
        v_k = self.bias_potentials(samples)
        h_k_next = self.tempered_height(v_k) 
        
        self.centers = torch.cat([self.centers, samples])
        self.heights = torch.cat([self.heights, h_k_next])

        return v_k
    

def secondary_structure_bias_potential(ss, mean:float, sigma: float):
    """
    Apply a potential that penalizes sturctures which move away from the target ensemble distribution
    Args:
        ss: secondary structure from client.decode(protein)
    """
    frac =9999

    
    w = torch.exp(-0.5 *((frac - mean)/ sigma)**2)



def ensemble_distribution_potential(ss, mean, sigma):
    """
    Apply a potential that penalizes sturctures which move away from the target ensemble distribution

    Args:
        ss: secondary structure from client.decode(protein)
    """

    coil_percentage = (ss == COIL_TOKEN).sum() / len(ss) * 100

    assign = md.compute_dssp(traj, simplified=True)  #'H' 'E' or 'C'
    n_res = (assign != "NA").sum(axis=1)
    frac = (assign == "C").sum(axis=1) / n_res

    w = torch.exp(-0.5 *((x - mean)/ sigma)**2)


