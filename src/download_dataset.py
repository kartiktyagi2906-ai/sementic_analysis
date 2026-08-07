import os
import pandas as pd
import numpy as np

def prepare_dataset(output_dir="dataset"):
    """
    Downloads or builds a rich emotion & sentiment dataset.
    Labels: joy, sadness, anger, fear, surprise, love.
    """
    os.makedirs(output_dir, exist_ok=True)
    raw_path = os.path.join(output_dir, "raw_emotions.csv")
    
    # Dataset templates representing natural expressions across 6 primary emotion categories
    data_samples = [
        # Joy
        ("I am feeling so incredibly happy and blessed today!", "joy"),
        ("This is the best news I have heard all month, super excited!", "joy"),
        ("We won the championship and celebrated with all our friends!", "joy"),
        ("What a beautiful sunny morning filled with positivity and warmth.", "joy"),
        ("I achieved my dream job offer and I cannot stop smiling!", "joy"),
        ("Spending quality time with my family makes my heart full of happiness.", "joy"),
        ("The concert was energetic, uplifting, and totally unforgettable!", "joy"),
        ("I got a perfect score on my final project and feel so accomplished.", "joy"),
        ("Everything is going smoothly and I feel deeply contented.", "joy"),
        ("Laughing with old friends is the best medicine in the world.", "joy"),
        
        # Sadness
        ("I feel terribly heartbroken and lonely after losing my friend.", "sadness"),
        ("It pains me so deeply to see everything fall apart around me.", "sadness"),
        ("I am drowning in tears and feel completely hopeless today.", "sadness"),
        ("The disappointment of failing after trying so hard hurts immensely.", "sadness"),
        ("I miss the old memories and feel an overwhelming sense of grief.", "sadness"),
        ("Everything feels dull, dark, and gloomy in my life right now.", "sadness"),
        ("I couldn't save the project and it breaks my heart into pieces.", "sadness"),
        ("Feeling isolated and misunderstood by everyone around me.", "sadness"),
        ("The news of the accident filled the whole room with sorrow.", "sadness"),
        ("I feel exhausted and emotionally drained from all the misery.", "sadness"),
        
        # Anger
        ("I am furious at how unfair and dishonest this decision was!", "anger"),
        ("Stop disrespecting me and ruining all the work I did!", "anger"),
        ("This terrible customer service makes me want to scream in rage.", "anger"),
        ("I am enraged by their constant lies and betrayal.", "anger"),
        ("He insulted my effort openly and I am absolutely boiling inside.", "anger"),
        ("This corrupt system makes my blood boil with intense frustration.", "anger"),
        ("I cannot tolerate this nonsense any longer, it is unacceptable!", "anger"),
        ("They stole my credit and acted like nothing happened!", "anger"),
        ("I am disgusted and angry at the toxic behavior shown today.", "anger"),
        ("How dare you blame others for your own catastrophic mistakes!", "anger"),

        # Fear
        ("I am terrified of what might happen in the upcoming surgery.", "fear"),
        ("The loud mysterious sound in the dark hallway scared me to death.", "fear"),
        ("I have an unsettling anxiety that something terrible is about to occur.", "fear"),
        ("Walking alone at midnight through the dark alley was terrifying.", "fear"),
        ("My hands are shaking with nervousness before this major speech.", "fear"),
        ("The turbulent flight caused extreme panic among all passengers.", "fear"),
        ("I dread the consequences if our plan fails unexpectedly.", "fear"),
        ("I feel vulnerable, frightened, and unsafe in this environment.", "fear"),
        ("The sudden thunder stroke terrified everyone in the house.", "fear"),
        ("I am worried sick about the test results coming out tomorrow.", "fear"),

        # Surprise
        ("Wow, I completely did not expect to see you here today!", "surprise"),
        ("What a astonishing plot twist, I am thoroughly shocked!", "surprise"),
        ("I was amazed when they announced my name for the award!", "surprise"),
        ("Unbelievable! I never thought this could ever be possible.", "surprise"),
        ("I was caught completely off guard by the unexpected gift.", "surprise"),
        ("My jaw dropped when I saw the breathtaking view of the mountains.", "surprise"),
        ("It came as a total shock to everyone in the entire department.", "surprise"),
        ("I am stunned by how rapidly technology has advanced.", "surprise"),
        ("Who would have guessed that the mystery was solved so fast!", "surprise"),
        ("What a pleasant surprise to receive a letter from my old mentor!", "surprise"),

        # Love
        ("I adore you with all my heart and soul forever.", "love"),
        ("You mean the absolute world to me and I cherish every moment together.", "love"),
        ("Sending you warm hugs, affection, and endless love today.", "love"),
        ("I feel so deeply loved, cared for, and appreciated by you.", "love"),
        ("Your kindness and compassion always inspire me to be better.", "love"),
        ("I am so grateful to have such a loving partner by my side.", "love"),
        ("Pure love and affection light up my life when I am with you.", "love"),
        ("Thank you for being my rock and holding me with affection.", "love"),
        ("I fall in love with your smile more and more every single day.", "love"),
        ("True friendship and genuine care are the greatest gifts of love.", "love")
    ]
    
    # Expand dataset synthetically to ensure robust ML training (1200+ samples)
    expanded_rows = []
    np.random.seed(42)
    
    modifiers = [
        "Honestly,", "Truly,", "To be frank,", "Without a doubt,", "In fact,",
        "I must admit,", "Deep down,", "Clearly,", "Surprisingly,", "Right now,"
    ]
    
    intensifiers = [
        "really", "so", "extremely", "very", "immensely", "incredibly", "totally", "absolutely"
    ]

    for text, label in data_samples:
        expanded_rows.append({"text": text, "label": label})
        for mod in modifiers[:4]:
            expanded_rows.append({"text": f"{mod} {text.lower()}", "label": label})
        for _ in range(15):
            word_list = text.split()
            if len(word_list) > 3:
                idx = np.random.randint(1, len(word_list)-1)
                word_list.insert(idx, np.random.choice(intensifiers))
                new_text = " ".join(word_list)
                expanded_rows.append({"text": new_text, "label": label})

    df = pd.DataFrame(expanded_rows).drop_duplicates()
    df.to_csv(raw_path, index=False)
    print(f"Dataset successfully created at '{raw_path}' with {len(df)} records.")
    return df

if __name__ == "__main__":
    prepare_dataset()
