import numpy as np
import warnings

# Suppress minor numpy warnings for clean output
class CARE_IVPNS_Calculator:
    def __init__(self, ivpns_matrix, criterion_types, target_values=None, alpha=0.5, epsilon=0.0001):
        self.types = criterion_types
        self.targets = target_values if target_values else [None] * len(criterion_types)
        self.alpha = alpha
        self.eps = epsilon
        
        # Convert IVPNS matrix to Crisp matrix (self.A)
        self.A = self._convert_ivpns_to_crisp(ivpns_matrix)
        self.m, self.n = self.A.shape

    def _convert_ivpns_to_crisp(self, ivpns_matrix):
        """Converts the IVPNS matrix into a crisp decision matrix using a score function."""
        m = len(ivpns_matrix)
        n = len(ivpns_matrix[0])
        crisp_matrix = np.zeros((m, n))
        
        for i in range(m):
            for j in range(n):
                crisp_matrix[i, j] = self._score_ivpns(ivpns_matrix[i][j])
        return crisp_matrix
        
    def _score_ivpns(self, element):
        """Standard Score Function for Interval-Valued Pythagorean Neutrosophic Sets."""
        T_L, T_U = element[0]
        I_L, I_U = element[1]
        F_L, F_U = element[2]
        score = (2 + T_L**2 + T_U**2 - I_L**2 - I_U**2 - F_L**2 - F_U**2) / 4.0
        return score

    def normalize_matrix(self):
        """Step S2: Normalized decision matrix based on criterion types."""
        self.R = np.zeros_like(self.A)
        for j in range(self.n):
            col = self.A[:, j]
            
            if self.types[j] == 'beneficial':
                max_val = np.max(col)
                self.R[:, j] = col / max_val if max_val != 0 else self.eps
                
            elif self.types[j] == 'non-beneficial':
                min_val = np.min(col)
                self.R[:, j] = np.where(col != 0, min_val / col, self.eps)
                
            elif self.types[j] == 'target':
                target = self.targets[j]
                diff = np.abs(col - target)
                max_diff = np.max(diff)
                if max_diff == 0:
                    self.R[:, j] = 1.0
                else:
                    self.R[:, j] = 1 - (diff / max_diff)
            
            # Apply numerical stability (epsilon) where normalized value is exactly 0
            self.R[self.R[:, j] == 0, j] = self.eps
            
        return self.R

    def compute_weights(self):
        """Executes Steps S2 through S7 to find the final normalized weights."""
        # S2: Normalization
        R = self.normalize_matrix()

        # S3: Probability Matrix
        col_sums = R.sum(axis=0)
        col_sums[col_sums == 0] = self.eps 
        self.P = R / col_sums

        # S4: Calculate Entropy-based information
        k = 1 / np.log(self.m)
        self.entropy = np.zeros(self.n)
        
        # We use a masking method here to mathematically ensure 0*ln(0) = 0 exactly like standard limits
        for j in range(self.n):
            p_j = self.P[:, j]
            valid_p = p_j[p_j > 0] 
            self.entropy[j] = -k * np.sum(valid_p * np.log(valid_p))
        
        self.d = 1 - self.entropy

        # S5: Total information and Removal effect
        D_total = np.sum(self.d)
        self.E_tilde = np.zeros(self.n)
        for j in range(self.n):
            D_minus_j = D_total - self.d[j] 
            self.E_tilde[j] = np.abs(D_total - D_minus_j)

        # S6: Adjust removal effect using Alpha
        self.d_tilde = self.E_tilde ** self.alpha

        # S7: Determine final normalized weight
        total_d_tilde = np.sum(self.d_tilde)
        self.W = self.d_tilde / total_d_tilde
        return self.W

# ==========================================
# TEST RUN / USAGE EXAMPLE
# ==========================================
if __name__ == "__main__":
    # Your Data
    data = [
        [ [[0.60, 0.70], [0.20, 0.30], [0.15, 0.25]], [[0.50, 0.60], [0.25, 0.35], [0.20, 0.30]], [[0.30, 0.40], [0.45, 0.55], [0.40, 0.50]], [[0.40, 0.50], [0.35, 0.45], [0.30, 0.40]], [[0.70, 0.80], [0.15, 0.25], [0.10, 0.20]] ],
        [ [[0.85, 0.90], [0.05, 0.15], [0.05, 0.10]], [[0.60, 0.70], [0.20, 0.30], [0.15, 0.25]], [[0.40, 0.50], [0.35, 0.45], [0.30, 0.40]], [[0.30, 0.40], [0.45, 0.55], [0.40, 0.50]], [[0.85, 0.90], [0.05, 0.15], [0.05, 0.10]] ],
        [ [[0.40, 0.50], [0.35, 0.45], [0.30, 0.40]], [[0.30, 0.40], [0.45, 0.55], [0.40, 0.50]], [[0.60, 0.70], [0.20, 0.30], [0.15, 0.25]], [[0.20, 0.30], [0.50, 0.60], [0.55, 0.65]], [[0.40, 0.50], [0.35, 0.45], [0.30, 0.40]] ],
        [ [[0.70, 0.80], [0.15, 0.25], [0.10, 0.20]], [[0.85, 0.90], [0.05, 0.15], [0.05, 0.10]], [[0.40, 0.50], [0.35, 0.45], [0.30, 0.40]], [[0.70, 0.80], [0.15, 0.25], [0.10, 0.20]], [[0.60, 0.70], [0.20, 0.30], [0.15, 0.25]] ]
    ]
    
    c_types = ['beneficial', 'beneficial', 'non-beneficial', 'non-beneficial', 'beneficial']
    targets = [None, None, None, None, None] 
    
    calculator = CARE_IVPNS_Calculator(ivpns_matrix=data, criterion_types=c_types, target_values=targets, alpha=0.5)
    final_weights = calculator.compute_weights()

    # --- DEBUGGING PRINTS TO COMPARE WITH EXCEL ---
    np.set_printoptions(precision=4, suppress=True) # Makes arrays print neatly
    
    print("1. CRISP MATRIX (A) [Check this first!] :")
    print(calculator.A)
    print("\n2. NORMALIZED MATRIX (R) [S2] :")
    print(calculator.R)
    print("\n3. PROBABILITY MATRIX (P) [S3] :")
    print(calculator.P)
    print("\n4. ENTROPY (e_j) [S4] :")
    print(calculator.entropy)
    
    print("\n--- CARE_IVPNS Final Criteria Weights [S7] ---")
    for idx, weight in enumerate(final_weights):
        print(f"Criterion C{idx+1} Weight: {weight:.4f}")
