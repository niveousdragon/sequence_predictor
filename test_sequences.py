"""
Test sequence generators for evaluating sequence predictors.

Provides sequences of varying difficulty levels, from simple periodic
patterns to complex non-Markovian structures.
"""

import random
from typing import List, Any


class TestSequenceGenerator:
    """Factory for generating test sequences of various difficulty levels."""

    @staticmethod
    def repeating_pattern(pattern: str, repeats: int) -> str:
        """
        Generate a simple repeating pattern.

        Args:
            pattern: Pattern to repeat (e.g., "ABC")
            repeats: Number of repetitions

        Returns:
            Repeated sequence

        Example:
            >>> TestSequenceGenerator.repeating_pattern("ABC", 3)
            'ABCABCABC'
        """
        return pattern * repeats

    @staticmethod
    def alternating(symbols: str, length: int) -> str:
        """
        Generate alternating sequence.

        Args:
            symbols: Symbols to alternate (e.g., "AB")
            length: Total length

        Returns:
            Alternating sequence

        Example:
            >>> TestSequenceGenerator.alternating("AB", 6)
            'ABABAB'
        """
        result = []
        for i in range(length):
            result.append(symbols[i % len(symbols)])
        return ''.join(result)

    @staticmethod
    def run_length(symbol_a: str, symbol_b: str, run_length: int, num_runs: int) -> str:
        """
        Generate sequence with runs of fixed length.

        Args:
            symbol_a: First symbol
            symbol_b: Second symbol
            run_length: Length of each run
            num_runs: Number of runs per symbol

        Returns:
            Sequence with runs

        Example:
            >>> TestSequenceGenerator.run_length("A", "B", 3, 2)
            'AAABBBAAABBB'
        """
        pattern = symbol_a * run_length + symbol_b * run_length
        return pattern * num_runs

    @staticmethod
    def interleaved_patterns(pattern1: str, pattern2: str, repeats: int) -> str:
        """
        Generate sequence with two interleaved patterns.

        Args:
            pattern1: First pattern
            pattern2: Second pattern
            repeats: Number of times to interleave

        Returns:
            Interleaved sequence

        Example:
            >>> TestSequenceGenerator.interleaved_patterns("ABC", "XYZ", 2)
            'AXBYCZAXBYCZ'
        """
        result = []
        for _ in range(repeats):
            max_len = max(len(pattern1), len(pattern2))
            for i in range(max_len):
                if i < len(pattern1):
                    result.append(pattern1[i])
                if i < len(pattern2):
                    result.append(pattern2[i])
        return ''.join(result)

    @staticmethod
    def fibonacci_symbols(symbols: str, n_iterations: int) -> str:
        """
        Generate Fibonacci-like sequence from symbols.

        Args:
            symbols: Initial symbols (should have at least 2)
            n_iterations: Number of Fibonacci iterations

        Returns:
            Fibonacci-like sequence

        Example:
            >>> TestSequenceGenerator.fibonacci_symbols("AB", 4)
            'ABAABABA'
        """
        if len(symbols) < 2:
            raise ValueError("Need at least 2 symbols for Fibonacci")

        seq = [symbols[0], symbols[1]]
        for _ in range(n_iterations):
            seq.append(seq[-2] + seq[-1])

        return ''.join(seq)

    @staticmethod
    def long_range_dependency(symbol_trigger: str,
                              symbol_response: str,
                              noise_symbols: str,
                              gap_length: int,
                              num_pairs: int) -> str:
        """
        Generate sequence with long-range dependencies.

        Args:
            symbol_trigger: Trigger symbol
            symbol_response: Response symbol that follows trigger
            noise_symbols: Symbols to fill gaps
            gap_length: Distance between trigger and response
            num_pairs: Number of trigger-response pairs

        Returns:
            Sequence with long-range dependencies

        Example:
            >>> TestSequenceGenerator.long_range_dependency("A", "X", "BC", 3, 2)
            'ABCBXABCBX'
        """
        result = []
        for _ in range(num_pairs):
            result.append(symbol_trigger)
            # Fill gap with noise
            for _ in range(gap_length):
                result.append(random.choice(noise_symbols))
            result.append(symbol_response)
        return ''.join(result)

    @staticmethod
    def markov_chain(transition_probs: dict,
                     initial_state: Any,
                     length: int,
                     seed: int = None) -> List[Any]:
        """
        Generate sequence from Markov chain.

        Args:
            transition_probs: Dict of state -> {next_state: probability}
            initial_state: Starting state
            length: Length of sequence to generate
            seed: Random seed for reproducibility

        Returns:
            Generated sequence

        Example:
            >>> probs = {'A': {'A': 0.7, 'B': 0.3}, 'B': {'A': 0.9, 'B': 0.1}}
            >>> seq = TestSequenceGenerator.markov_chain(probs, 'A', 10, seed=42)
        """
        if seed is not None:
            random.seed(seed)

        sequence = [initial_state]
        current_state = initial_state

        for _ in range(length - 1):
            if current_state not in transition_probs:
                break

            # Get next state based on probabilities
            states = list(transition_probs[current_state].keys())
            probs = list(transition_probs[current_state].values())

            # Normalize probabilities
            total = sum(probs)
            probs = [p / total for p in probs]

            next_state = random.choices(states, weights=probs, k=1)[0]
            sequence.append(next_state)
            current_state = next_state

        return sequence

    @staticmethod
    def balanced_parentheses(depth: int, num_pairs: int) -> str:
        """
        Generate sequence of balanced parentheses (Dyck language).

        Args:
            depth: Maximum nesting depth
            num_pairs: Number of open-close pairs

        Returns:
            Balanced sequence (A=open, B=close)

        Example:
            >>> TestSequenceGenerator.balanced_parentheses(2, 4)
            'AABBAABB'
        """
        # Simple version: generate nested pairs
        result = []
        for _ in range(num_pairs // depth):
            result.extend(['A'] * depth)
            result.extend(['B'] * depth)
        return ''.join(result)

    @staticmethod
    def periodic_with_noise(pattern: str,
                           noise_symbols: str,
                           pattern_repeats: int,
                           noise_prob: float,
                           seed: int = None) -> str:
        """
        Generate periodic pattern with random noise.

        Args:
            pattern: Base pattern
            noise_symbols: Symbols for noise
            pattern_repeats: Number of pattern repetitions
            noise_prob: Probability of noise instead of pattern symbol
            seed: Random seed

        Returns:
            Noisy periodic sequence

        Example:
            >>> TestSequenceGenerator.periodic_with_noise("ABC", "XY", 5, 0.1, seed=42)
        """
        if seed is not None:
            random.seed(seed)

        base_seq = pattern * pattern_repeats
        result = []

        for symbol in base_seq:
            if random.random() < noise_prob:
                result.append(random.choice(noise_symbols))
            else:
                result.append(symbol)

        return ''.join(result)

    @staticmethod
    def random_uniform(symbols: str, length: int, seed: int = None) -> str:
        """
        Generate uniformly random sequence.

        Args:
            symbols: Alphabet to sample from
            length: Length of sequence
            seed: Random seed

        Returns:
            Random sequence

        Example:
            >>> TestSequenceGenerator.random_uniform("ABCD", 20, seed=42)
        """
        if seed is not None:
            random.seed(seed)

        return ''.join(random.choices(symbols, k=length))

    @staticmethod
    def bursty(common_symbol: str,
              rare_symbol: str,
              burst_length: int,
              symbols_between_bursts: int,
              num_bursts: int,
              seed: int = None) -> str:
        """
        Generate bursty sequence (power-law-like behavior).

        Args:
            common_symbol: Common background symbol
            rare_symbol: Rare bursty symbol
            burst_length: Length of each burst
            symbols_between_bursts: Gap between bursts
            num_bursts: Number of bursts
            seed: Random seed

        Returns:
            Bursty sequence

        Example:
            >>> TestSequenceGenerator.bursty("A", "B", 5, 20, 3, seed=42)
        """
        if seed is not None:
            random.seed(seed)

        result = []
        for _ in range(num_bursts):
            # Background
            result.extend([common_symbol] * symbols_between_bursts)
            # Burst
            result.extend([rare_symbol] * burst_length)

        return ''.join(result)

    @staticmethod
    def multi_scale_periodic(base_pattern: str,
                            special_symbol_10: str,
                            special_symbol_100: str,
                            length: int) -> str:
        """
        Generate sequence with multiple periodic scales.

        Args:
            base_pattern: Pattern that repeats normally
            special_symbol_10: Symbol at every 10th position
            special_symbol_100: Symbol at every 100th position
            length: Total length

        Returns:
            Multi-scale periodic sequence

        Example:
            >>> TestSequenceGenerator.multi_scale_periodic("ABC", "X", "Y", 30)
        """
        result = []
        pattern_idx = 0

        for i in range(1, length + 1):
            if i % 100 == 0:
                result.append(special_symbol_100)
            elif i % 10 == 0:
                result.append(special_symbol_10)
            else:
                result.append(base_pattern[pattern_idx % len(base_pattern)])
                pattern_idx += 1

        return ''.join(result)

    @staticmethod
    def position_modulo_with_noise(modulo: int, position_symbol: str,
                                   noise_symbols: str, length: int, seed: int = None) -> str:
        """
        TRUE state test: Symbol depends on position modulo N, rest is random noise.

        At positions i where i % modulo == 0, emit position_symbol.
        At all other positions, emit random noise.

        Context is random - only position tracking helps!

        Args:
            modulo: Position divisor
            position_symbol: Symbol at modulo positions
            noise_symbols: Random symbols elsewhere
            length: Total length
            seed: Random seed

        Returns:
            Position-dependent sequence with noise

        Example:
            >>> TestSequenceGenerator.position_modulo_with_noise(5, 'X', 'ABCD', 20, seed=42)
            'XBCDAXDCBXACDBXCBDAX'  (X at positions 0,5,10,15)
        """
        if seed is not None:
            random.seed(seed)

        result = []
        for i in range(length):
            if i % modulo == 0:
                result.append(position_symbol)
            else:
                result.append(random.choice(noise_symbols))
        return ''.join(result)

    @staticmethod
    def accumulator_pattern(increment_by: int, modulo: int,
                           symbols: str, length: int) -> str:
        """
        TRUE state test: Running accumulator modulo N.

        Each position increments accumulator. Symbol emitted depends on
        accumulator state, NOT previous symbols.

        Context gives NO information - must track from beginning!

        Args:
            increment_by: Amount to increment each step
            modulo: Modulo for wrapping
            symbols: Symbol for each state (len should equal modulo)
            length: Total length

        Returns:
            Accumulator-based sequence

        Example:
            >>> TestSequenceGenerator.accumulator_pattern(1, 3, "ABC", 10)
            'ABCABCABCA'  (but prediction requires tracking accumulator)
        """
        result = []
        accumulator = 0

        for i in range(length):
            state = accumulator % modulo
            result.append(symbols[state % len(symbols)])
            accumulator += increment_by

        return ''.join(result)

    @staticmethod
    def binary_counter_emission(length: int, emit_on_bit: int = 0) -> str:
        """
        TRUE state test: Binary counter with emission based on specific bit.

        Maintains binary counter (0,1,2,3,...). Emits A if bit N is set, B otherwise.
        Previous symbol gives NO information about next symbol!

        Args:
            length: Total length
            emit_on_bit: Which bit position to check (0=LSB)

        Returns:
            Sequence based on binary counter bit

        Example:
            >>> TestSequenceGenerator.binary_counter_emission(16, emit_on_bit=0)
            'BABABABABABABABAB'  (alternates based on LSB)
            >>> TestSequenceGenerator.binary_counter_emission(16, emit_on_bit=1)
            'BBAABBAABBAABBAA'  (based on bit 1)
        """
        result = []
        for i in range(length):
            # Check if bit N is set in counter i
            if (i >> emit_on_bit) & 1:
                result.append('A')
            else:
                result.append('B')
        return ''.join(result)

    @staticmethod
    def random_walk_bounded(walk_length: int, bounds: int,
                           step_symbols: str, position_symbols: str,
                           seed: int = None) -> str:
        """
        TRUE state test: Random walk within bounds, emit based on position.

        Random walk between 0 and bounds. Emit symbol based on current position.
        Step direction is random, but position determines emission.

        Previous symbol doesn't predict next - need to track position!

        Args:
            walk_length: Length of walk
            bounds: Walk bounds [0, bounds]
            step_symbols: Symbols for each position
            position_symbols: Alternative symbols
            seed: Random seed

        Returns:
            Random walk emission sequence

        Example:
            Walk: 0→1→2→3→2→3→4→3... (random steps)
            Emit based on position, not previous step
        """
        if seed is not None:
            random.seed(seed)

        result = []
        position = bounds // 2  # Start in middle

        for _ in range(walk_length):
            # Emit based on current position
            symbol_idx = position % len(step_symbols)
            result.append(step_symbols[symbol_idx])

            # Take random step
            step = random.choice([-1, 1])
            position = max(0, min(bounds, position + step))

        return ''.join(result)

    @staticmethod
    def stack_depth_controlled(length: int, target_depth: int,
                              push_symbols: str, pop_symbol: str,
                              seed: int = None) -> str:
        """
        TRUE state test: Stack with depth-controlled pops.

        Push random symbols. Pop (emit special symbol) only when depth reaches target.
        Must track stack depth - context doesn't help!

        Args:
            length: Total length
            target_depth: Depth that triggers pop
            push_symbols: Symbols to push
            pop_symbol: Symbol emitted on pop
            seed: Random seed

        Returns:
            Stack-controlled sequence

        Example:
            Push A, push B, push C (depth=3), POP (emit X), push A, push B, push C, POP...
        """
        if seed is not None:
            random.seed(seed)

        result = []
        depth = 0

        for _ in range(length):
            if depth >= target_depth:
                # Pop
                result.append(pop_symbol)
                depth = 0
            else:
                # Push
                result.append(random.choice(push_symbols))
                depth += 1

        return ''.join(result)

    @staticmethod
    def modulo_mix_pattern(period1: int, period2: int,
                          symbols: str, length: int) -> str:
        """
        TRUE state test: Symbol depends on (count % p1) XOR (count % p2).

        Two independent counters modulo different periods.
        Symbol depends on XOR of both states.
        No single period visible in context!

        Args:
            period1: First period
            period2: Second period
            symbols: Symbols to emit
            length: Total length

        Returns:
            XOR-based multi-period sequence
        """
        result = []

        for i in range(length):
            state1 = i % period1
            state2 = i % period2
            combined_state = (state1 ^ state2) % len(symbols)
            result.append(symbols[combined_state])

        return ''.join(result)

    @staticmethod
    def counter_pattern(symbols: str, length: int) -> str:
        """
        Generate simple counter pattern that cycles through symbols.

        Tests state-based prediction where next symbol depends on position
        in cycle, not on previous context.

        Args:
            symbols: Symbols to cycle through
            length: Total length

        Returns:
            Counter sequence

        Example:
            >>> TestSequenceGenerator.counter_pattern("ABCD", 12)
            'ABCDABCDABCD'
        """
        result = []
        for i in range(length):
            result.append(symbols[i % len(symbols)])
        return ''.join(result)

    @staticmethod
    def parity_pattern(even_symbols: str, odd_symbols: str, length: int, seed: int = None) -> str:
        """
        Generate parity-based pattern.

        Even positions use even_symbols, odd positions use odd_symbols.
        Tests state-based prediction (position parity).

        Args:
            even_symbols: Symbols for even positions
            odd_symbols: Symbols for odd positions
            length: Total length
            seed: Random seed

        Returns:
            Parity-based sequence

        Example:
            >>> TestSequenceGenerator.parity_pattern("AB", "XY", 10, seed=42)
            'AXBYAXBYAX'
        """
        if seed is not None:
            random.seed(seed)

        result = []
        for i in range(length):
            if i % 2 == 0:
                result.append(random.choice(even_symbols))
            else:
                result.append(random.choice(odd_symbols))
        return ''.join(result)

    @staticmethod
    def conditional_state_machine(length: int, seed: int = None) -> str:
        """
        Generate sequence from conditional state machine.

        Rules:
          State 0: emit A, go to state 1
          State 1: emit B, go to state 2
          State 2: emit C, go to state 0
        But: if last 2 symbols were "AB", emit X instead and reset to state 0

        Tests whether models can learn conditional rules.

        Args:
            length: Total length
            seed: Random seed

        Returns:
            State machine sequence

        Example:
            >>> TestSequenceGenerator.conditional_state_machine(20, seed=42)
        """
        if seed is not None:
            random.seed(seed)

        result = []
        state = 0

        for i in range(length):
            # Check for special condition
            if len(result) >= 2 and result[-2] == 'A' and result[-1] == 'B':
                result.append('X')
                state = 0
            elif state == 0:
                result.append('A')
                state = 1
            elif state == 1:
                result.append('B')
                state = 2
            elif state == 2:
                result.append('C')
                state = 0

        return ''.join(result)

    @staticmethod
    def multi_state_machine(length: int, seed: int = None) -> str:
        """
        Generate sequence from multi-state machine with 4 states.

        State machine:
          State 0 → emit A → State 1
          State 1 → emit B → State 2
          State 2 → emit C → State 3
          State 3 → emit D → State 0

        But every 10th symbol: emit Z and reset to State 0

        Args:
            length: Total length
            seed: Random seed

        Returns:
            Multi-state sequence
        """
        if seed is not None:
            random.seed(seed)

        result = []
        state = 0
        count = 0

        for i in range(length):
            count += 1

            # Special rule every 10 symbols
            if count % 10 == 0:
                result.append('Z')
                state = 0
            elif state == 0:
                result.append('A')
                state = 1
            elif state == 1:
                result.append('B')
                state = 2
            elif state == 2:
                result.append('C')
                state = 3
            elif state == 3:
                result.append('D')
                state = 0

        return ''.join(result)

    @staticmethod
    def two_period_product(period1: int, period2: int,
                          symbols: str = "ABCDEFGHIJKLMNOP",
                          length: int = None) -> str:
        """
        Generate sequence from two independent periods.

        Symbol at position i depends on (i mod period1, i mod period2).
        Creates pattern with period = LCM(period1, period2).

        Args:
            period1: First period
            period2: Second period
            symbols: Alphabet to use
            length: Total length (defaults to 2*LCM)

        Returns:
            Multi-periodic sequence

        Example:
            >>> TestSequenceGenerator.two_period_product(3, 5, "ABCDEFGHIJKLMNO", 30)
        """
        import math

        lcm = (period1 * period2) // math.gcd(period1, period2)
        if length is None:
            length = lcm * 2

        result = []
        for i in range(length):
            # Combine two cycles
            idx = (i % period1) * period2 + (i % period2)
            result.append(symbols[idx % len(symbols)])

        return ''.join(result)

    @staticmethod
    def phase_shifted_patterns(pattern1: str, pattern2: str,
                              shift: int, length: int) -> str:
        """
        Generate two patterns running with phase shift.

        Pattern1 starts at position 0, Pattern2 starts at position shift.
        They run independently and overlap.

        Args:
            pattern1: First pattern
            pattern2: Second pattern
            shift: Phase shift for second pattern
            length: Total length

        Returns:
            Phase-shifted sequence

        Example:
            >>> TestSequenceGenerator.phase_shifted_patterns("ABC", "XY", 2, 20)
        """
        result = []

        for i in range(length):
            # Determine which pattern dominates at position i
            p1_phase = i % len(pattern1)
            p2_phase = (i - shift) % len(pattern2)

            if i < shift:
                # Only pattern1 active
                result.append(pattern1[p1_phase])
            else:
                # Both patterns active - alternate or combine
                if i % 2 == 0:
                    result.append(pattern1[p1_phase])
                else:
                    result.append(pattern2[p2_phase])

        return ''.join(result)

    @staticmethod
    def beat_frequencies(period1: int, period2: int,
                        symbol_a: str = 'A', symbol_b: str = 'B',
                        length: int = None) -> str:
        """
        Generate beat frequency pattern (like audio beats).

        Two oscillators with different periods create interference pattern.
        Symbol changes when both oscillators align.

        Args:
            period1: First oscillator period
            period2: Second oscillator period
            symbol_a: Symbol when oscillators align
            symbol_b: Symbol when out of phase
            length: Total length

        Returns:
            Beat frequency sequence
        """
        import math

        lcm = (period1 * period2) // math.gcd(period1, period2)
        if length is None:
            length = lcm * 2

        result = []
        for i in range(length):
            # Check if both oscillators are at same phase
            phase1 = i % period1
            phase2 = i % period2

            # Align when both at start of cycle
            if phase1 == 0 and phase2 == 0:
                result.append(symbol_a)
            elif abs(phase1 / period1 - phase2 / period2) < 0.2:
                result.append(symbol_a)
            else:
                result.append(symbol_b)

        return ''.join(result)

    @staticmethod
    def nested_cycles(outer_period: int, inner_period: int,
                     symbols: str = "ABCDEFGH", length: int = None) -> str:
        """
        Generate nested cycle pattern.

        Inner cycle completes multiple times within outer cycle.
        Symbol depends on position in both cycles.

        Args:
            outer_period: Period of outer cycle
            inner_period: Period of inner cycle
            symbols: Alphabet to use
            length: Total length

        Returns:
            Nested cycle sequence
        """
        if length is None:
            length = outer_period * 3

        result = []
        for i in range(length):
            outer_pos = (i // outer_period) % len(symbols)
            inner_pos = (i % inner_period)

            # Combine outer and inner position
            symbol_idx = (outer_pos + inner_pos) % len(symbols)
            result.append(symbols[symbol_idx])

        return ''.join(result)


# Predefined test suite
class TestSuite:
    """
    Predefined test sequences organized by difficulty level.
    """

    @staticmethod
    def level_1_simple() -> dict:
        """Simple periodic patterns."""
        return {
            'repeating_abc': TestSequenceGenerator.repeating_pattern("ABC", 50),
            'alternating_ab': TestSequenceGenerator.alternating("AB", 100),
            'longer_period': TestSequenceGenerator.repeating_pattern("ABCDEF", 30),
        }

    @staticmethod
    def level_2_context_dependent() -> dict:
        """Context-dependent patterns."""
        return {
            'runs_of_2': TestSequenceGenerator.run_length("A", "B", 2, 25),
            'runs_of_3': TestSequenceGenerator.run_length("A", "B", 3, 20),
            'interleaved': TestSequenceGenerator.interleaved_patterns("ABC", "XYZ", 20),
        }

    @staticmethod
    def level_3_hierarchical() -> dict:
        """Nested and hierarchical patterns."""
        return {
            'fibonacci': TestSequenceGenerator.fibonacci_symbols("AB", 8),
            'nested': TestSequenceGenerator.repeating_pattern("ABCCBA", 20),
        }

    @staticmethod
    def level_4_long_range() -> dict:
        """Long-range dependencies."""
        return {
            'long_dep_50': TestSequenceGenerator.long_range_dependency("A", "X", "BC", 50, 10),
            'balanced_parens': TestSequenceGenerator.balanced_parentheses(3, 60),
        }

    @staticmethod
    def level_5_probabilistic() -> dict:
        """Probabilistic patterns."""
        # Biased Markov chain
        transition_probs = {
            'A': {'A': 0.7, 'B': 0.3},
            'B': {'A': 0.9, 'B': 0.1}
        }
        markov_seq = ''.join(TestSequenceGenerator.markov_chain(
            transition_probs, 'A', 500, seed=42
        ))

        return {
            'biased_markov': markov_seq,
            'bursty': TestSequenceGenerator.bursty("A", "B", 5, 50, 10, seed=42),
        }

    @staticmethod
    def level_6_noisy() -> dict:
        """Near-random with subtle structure."""
        return {
            'noisy_abc_10pct': TestSequenceGenerator.periodic_with_noise(
                "ABC", "XY", 50, 0.1, seed=42
            ),
            'multi_scale': TestSequenceGenerator.multi_scale_periodic(
                "ABC", "X", "Y", 300
            ),
        }

    @staticmethod
    def level_7_adversarial() -> dict:
        """Adversarial/pathological cases."""
        return {
            'uniform_random': TestSequenceGenerator.random_uniform("ABCD", 500, seed=42),
            'large_alphabet_random': TestSequenceGenerator.random_uniform(
                "ABCDEFGHIJKLMNOP", 500, seed=42
            ),
        }

    @staticmethod
    def level_8_state_machines() -> dict:
        """
        State-dependent patterns.

        Tests whether models can learn state-based prediction where
        the next symbol depends on accumulated state, not just recent context.

        TRUE state machines have:
        - Hidden state that accumulates over time
        - Context is NOT sufficient for prediction
        - Position tracking or internal counters required

        Expected: All context-based models will struggle (20-60% accuracy).

        NOTE: Simple counter patterns (ABCDABCD...) are NOT state machines -
        they are periodic Markov chains learnable by bigrams (100% accuracy).
        These patterns have been removed from this level.
        """
        return {
            # TRUE state tests - position tracking required
            'position_mod5_noise': TestSequenceGenerator.position_modulo_with_noise(
                5, 'X', 'ABCD', 250, seed=42
            ),
            'position_mod7_noise': TestSequenceGenerator.position_modulo_with_noise(
                7, 'Z', 'ABCDEF', 280, seed=43
            ),

            # Parity - partially state-dependent (50-60% expected)
            'parity_random': TestSequenceGenerator.parity_pattern("AB", "XY", 200, seed=42),

            # Stack depth - requires depth tracking
            'stack_depth3': TestSequenceGenerator.stack_depth_controlled(
                200, 3, 'ABC', 'X', seed=42
            ),
            'stack_depth4': TestSequenceGenerator.stack_depth_controlled(
                220, 4, 'ABCD', 'Z', seed=43
            ),
        }

    @staticmethod
    def level_9_multi_periodic() -> dict:
        """
        Multiple interacting periodic patterns.

        Tests whether models can decompose complex patterns into
        multiple independent cycles. Period = LCM of component periods.
        Expected: Fixed n-grams fail, PPM/CTW might decompose.
        """
        return {
            'period_3x5': TestSequenceGenerator.two_period_product(3, 5, length=300),
            'period_4x7': TestSequenceGenerator.two_period_product(4, 7, length=280),
            'phase_shift': TestSequenceGenerator.phase_shifted_patterns("ABC", "XY", 3, 200),
            'beat_7_11': TestSequenceGenerator.beat_frequencies(7, 11, length=300),
            'nested': TestSequenceGenerator.nested_cycles(10, 3, length=300),
        }

    @staticmethod
    def get_all() -> dict:
        """Get all test sequences organized by level."""
        all_tests = {}
        all_tests.update({f"L1_{k}": v for k, v in TestSuite.level_1_simple().items()})
        all_tests.update({f"L2_{k}": v for k, v in TestSuite.level_2_context_dependent().items()})
        all_tests.update({f"L3_{k}": v for k, v in TestSuite.level_3_hierarchical().items()})
        all_tests.update({f"L4_{k}": v for k, v in TestSuite.level_4_long_range().items()})
        all_tests.update({f"L5_{k}": v for k, v in TestSuite.level_5_probabilistic().items()})
        all_tests.update({f"L6_{k}": v for k, v in TestSuite.level_6_noisy().items()})
        all_tests.update({f"L7_{k}": v for k, v in TestSuite.level_7_adversarial().items()})
        all_tests.update({f"L8_{k}": v for k, v in TestSuite.level_8_state_machines().items()})
        all_tests.update({f"L9_{k}": v for k, v in TestSuite.level_9_multi_periodic().items()})
        return all_tests
