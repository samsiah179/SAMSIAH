import streamlit as st
import numpy as np
import pandas as pd

# =====================================================================
# 1. CARE CALCULATOR CLASS (From your provided code)
# =====================================================================
class CARECalculator:
    def __init__(self, decision_matrix, criterion_types, target_values=None, alpha=0.5, epsilon=0.0001):
        self.x = np.array(decision_matrix, dtype=float)
        self.m, self.n = self.x.shape
        self.criterion_types = criterion_types
        self.target_values = target_values if target_values else [None] * self.n
        self.alpha = alpha
        self.epsilon = epsilon

        if self.m <= 1:
            raise ValueError("The number of alternatives (m) must be greater than 1 to compute log(m).")
        if not (0 < self.alpha < 1):
            raise ValueError("Alpha value must be between 0 and 1 (0 < alpha < 1).")

    def calculate_weights(self):
        self.r = np.zeros((self.m, self.n))

        for j in range(self.n):
            c_type = self.criterion_types[j]
            col = self.x[:, j]

            if c_type == 'beneficial':
                max_val = np.max(col)
                self.r[:, j] = col / max_val if max_val != 0 else 0

            elif c_type == 'non_beneficial':
                min_val = np.min(col)
                self.r[:, j] = min_val / np.where(col == 0, self.epsilon, col)

            elif c_type == 'target':
                target = self.target_values[j]
                if target is None:
                    raise ValueError(f"Specific target value is required for criterion C{j+1}")
                abs_diff = np.abs(col - target)
                max_abs_diff = np.max(abs_diff)
                if max_abs_diff == 0:
                    self.r[:, j] = 1.0  
                else:
                    self.r[:, j] = 1 - (abs_diff / max_abs_diff)
            else:
                raise ValueError(f"Criterion type '{c_type}' is not supported.")

        self.r[self.r == 0] = self.epsilon
        sum_r_col = np.sum(self.r, axis=0)
        self.p = self.r / sum_r_col
        k = 1.0 / np.log(self.m)
        self.e = -k * np.sum(self.p * np.log(self.p), axis=0)
        self.d = 1 - self.e
        self.D_total = np.sum(self.d)
        self.D_minus_j = self.D_total - self.d
        self.E_tilde = np.abs(self.D_total - self.D_minus_j)
        self.d_tilde = self.E_tilde ** self.alpha
        self.W_tilde = self.d_tilde / np.sum(self.d_tilde)

        return self.W_tilde

# =====================================================================
# 2. STREAMLIT USER INTERFACE
# =====================================================================
st.set_page_config(page_title="CARE Method Calculator", layout="wide")
st.title("CARE Method Calculator")
st.markdown("Calculate criteria weights using the CARE Method.")

# Create tabs for the 4 pages
tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ 1. Settings", 
    "✍️ 2. Input Matrix", 
    "🧮 3. Calculation Steps", 
    "📊 4. Output"
])

# Initialize session state variables
if 'num_alts' not in st.session_state:
    st.session_state.num_alts = 3
if 'num_crits' not in st.session_state:
    st.session_state.num_crits = 3

# --- TAB 1: SETTINGS ---
with tab1:
    st.header("Settings")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.num_alts = st.number_input("Number of Alternatives", min_value=2, max_value=20, value=st.session_state.num_alts)
    with col2:
        st.session_state.num_crits = st.number_input("Number of Criteria", min_value=2, max_value=20, value=st.session_state.num_crits)
    
    alpha = st.slider("Alpha Value (0 < alpha < 1)", min_value=0.01, max_value=0.99, value=0.50, step=0.01)
    
    st.subheader("Define Criteria Types")
    criterion_types = []
    target_values = []
    
    # Create rows for each criterion setup
    for i in range(st.session_state.num_crits):
        c1, c2 = st.columns([2, 1])
        with c1:
            c_type = st.selectbox(f"Criterion C{i+1} Type", ["Benefit", "Non-Benefit (Cost)", "Target"], key=f"type_{i}")
        with c2:
            if c_type == "Target":
                t_val = st.number_input(f"Target Value for C{i+1}", value=5.0, key=f"target_{i}")
                target_values.append(t_val)
            else:
                st.write("") # Spacing
                target_values.append(None)
        
        # Map UI selection to Python script requirements
        if c_type == "Benefit":
            criterion_types.append("beneficial")
        elif c_type == "Non-Benefit (Cost)":
            criterion_types.append("non_beneficial")
        else:
            criterion_types.append("target")

# --- TAB 2: INPUT PAGE ---
with tab2:
    st.header("Input Ratings")
    st.write("Please enter the ratings (e.g., 1-9) for each alternative with respect to each criterion.")
    
    # Generate empty dataframe for data entry
    row_names = [f"Alternative {i+1}" for i in range(st.session_state.num_alts)]
    col_names = [f"C{i+1}" for i in range(st.session_state.num_crits)]
    
    if 'input_df' not in st.session_state or st.session_state.input_df.shape != (st.session_state.num_alts, st.session_state.num_crits):
        st.session_state.input_df = pd.DataFrame(np.ones((st.session_state.num_alts, st.session_state.num_crits)), index=row_names, columns=col_names)
    
    # Interactive data editor
    edited_df = st.data_editor(st.session_state.input_df, use_container_width=True)

# --- TAB 3: CALCULATION PAGE ---
with tab3:
    st.header("Calculation Steps")
    
    if st.button("Run CARE Calculation", type="primary"):
        decision_matrix = edited_df.values.tolist()
        
        st.subheader("Step 1: Extracted Decision Matrix")
        st.dataframe(edited_df)
        
        try:
            # Initialize Calculator
            calculator = CARECalculator(
                decision_matrix=decision_matrix,
                criterion_types=criterion_types,
                target_values=target_values,
                alpha=alpha
            )
            
            # Execute
            final_weights = calculator.calculate_weights()
            
            # Save to session state so Output tab can access it
            st.session_state.calculator = calculator
            st.session_state.final_weights = final_weights
            st.session_state.calc_success = True
            
            # Display Steps
            st.subheader("Step 2: Normalized Matrix (R)")
            st.dataframe(pd.DataFrame(calculator.r, columns=col_names, index=row_names).style.format("{:.4f}"))
            
            st.subheader("Step 3: Probability Matrix (P)")
            st.dataframe(pd.DataFrame(calculator.p, columns=col_names, index=row_names).style.format("{:.4f}"))
            
            st.subheader("Step 4: Entropy (e_j) & Degree of Diversification (d_j)")
            step4_df = pd.DataFrame([calculator.e, calculator.d], columns=col_names, index=["Entropy (e_j)", "Diversification (d_j)"])
            st.dataframe(step4_df.style.format("{:.4f}"))
            
            st.subheader("Step 5 & 6: Removal Effect (E_tilde) & Adjusted (d_tilde)")
            step56_df = pd.DataFrame([calculator.E_tilde, calculator.d_tilde], columns=col_names, index=["E_tilde", f"d_tilde (alpha={alpha})"])
            st.dataframe(step56_df.style.format("{:.4f}"))
            
            st.success("Calculations completed successfully! Proceed to the Output tab.")
            
        except Exception as e:
            st.error(f"An error occurred during calculation: {e}")
            st.session_state.calc_success = False

# --- TAB 4: OUTPUT PAGE ---
with tab4:
    st.header("Final Criteria Weights")
    
    if 'calc_success' in st.session_state and st.session_state.calc_success:
        weights = st.session_state.final_weights
        col_names = [f"C{i+1}" for i in range(len(weights))]
        
        # Format as Dataframe for nice table
        result_df = pd.DataFrame({
            "Criterion": col_names,
            "Type": [st.session_state.get(f"type_{i}", criterion_types[i]) for i in range(len(weights))],
            "Weight": weights,
            "Percentage (%)": weights * 100
        })
        
        st.dataframe(
            result_df.style.format({"Weight": "{:.4f}", "Percentage (%)": "{:.2f}%"}), 
            use_container_width=True,
            hide_index=True
        )
        
        # Display as a Bar Chart
        st.subheader("Weight Distribution")
        chart_df = pd.DataFrame({"Weights": weights}, index=col_names)
        st.bar_chart(chart_df)
        
    else:
        st.info("Please go to the 'Calculation Steps' tab and click 'Run CARE Calculation' to see the output.")
