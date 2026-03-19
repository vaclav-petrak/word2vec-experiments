"""Explore new interesting word2vec analogies using the GloVe model."""

from gensim.models import KeyedVectors

model = KeyedVectors.load("glove-model.bin")

# New analogy candidates to explore
# Format: (positive_words, negative_words, description)
new_analogies = [
    # --- SCIENCE & INVENTION ---
    (['apple', 'microsoft'], ['google'], "Tech companies"),
    (['newton', 'relativity'], ['gravity'], "Scientists & theories"),
    (['darwin', 'physics'], ['biology'], "Scientists cross-field"),
    (['mars', 'earth'], ['sun'], "Planets"),
    (['electron', 'atom'], ['solar'], "Scale analogy"),
    (['telescope', 'ears'], ['eyes'], "Instruments & senses"),
    (['microscope', 'space'], ['cells'], "Instruments & domain"),

    # --- MYTHOLOGY & RELIGION ---
    (['zeus', 'rome'], ['greece'], "Greek to Roman gods"),
    (['thor', 'greece'], ['norse'], "Norse to Greek gods"),
    (['bible', 'islam'], ['christianity'], "Holy books"),
    (['mosque', 'christianity'], ['islam'], "Places of worship"),
    (['temple', 'christianity'], ['buddhism'], "Places of worship 2"),

    # --- MUSIC & ART ---
    (['beethoven', 'painting'], ['music'], "Artists cross-medium"),
    (['guitar', 'classical'], ['rock'], "Instruments & genre"),
    (['piano', 'rock'], ['classical'], "Instruments & genre 2"),
    (['rap', 'guitar'], ['beats'], "Genre & instrument"),
    (['madonna', 'rap'], ['pop'], "Artists & genre"),
    (['elvis', 'england'], ['america'], "Musicians & countries"),
    (['beatles', 'america'], ['england'], "Bands & countries"),

    # --- LANGUAGE & COUNTRIES ---
    (['sushi', 'italy'], ['japan'], "Food & countries"),
    (['pasta', 'japan'], ['italy'], "Food & countries 2"),
    (['croissant', 'germany'], ['france'], "Food & countries 3"),
    (['samurai', 'europe'], ['japan'], "Warriors"),
    (['knight', 'japan'], ['europe'], "Warriors 2"),
    (['sake', 'france'], ['japan'], "Drinks & countries"),
    (['wine', 'japan'], ['france'], "Drinks & countries 2"),
    (['whiskey', 'japan'], ['ireland'], "Drinks & countries 3"),
    (['tea', 'france'], ['england'], "Drinks & countries 4"),
    (['coffee', 'japan'], ['brazil'], "Drinks & countries 5"),

    # --- ANIMALS ---
    (['puppy', 'cat'], ['dog'], "Baby animals"),
    (['kitten', 'dog'], ['cat'], "Baby animals 2"),
    (['calf', 'horse'], ['cow'], "Baby animals 3"),
    (['lamb', 'cow'], ['sheep'], "Baby animals 4"),
    (['eagle', 'ocean'], ['sky'], "Animals & habitat"),
    (['shark', 'land'], ['ocean'], "Animals & habitat 2"),
    (['wolf', 'farm'], ['forest'], "Animals & habitat 3"),

    # --- GEOGRAPHY: MORE ---
    (['tokyo', 'france'], ['japan'], "Capital cities"),
    (['paris', 'japan'], ['france'], "Capital cities 2"),
    (['london', 'italy'], ['england'], "Capital cities 3"),
    (['moscow', 'china'], ['russia'], "Capital cities 4"),
    (['cairo', 'europe'], ['africa'], "Cities & continents"),
    (['sydney', 'europe'], ['australia'], "Cities & continents 2"),
    (['amazon', 'africa'], ['brazil'], "Rivers"),
    (['nile', 'america'], ['africa'], "Rivers 2"),
    (['alps', 'asia'], ['europe'], "Mountains"),
    (['himalayas', 'europe'], ['asia'], "Mountains 2"),
    (['sahara', 'north'], ['south'], "Deserts"),

    # --- ROYALTY & GOVERNMENT ---
    (['president', 'kingdom'], ['democracy'], "Government systems"),
    (['king', 'democracy'], ['monarchy'], "Government systems 2"),
    (['emperor', 'france'], ['japan'], "Rulers"),
    (['pharaoh', 'rome'], ['egypt'], "Rulers 2"),
    (['sultan', 'europe'], ['ottoman'], "Rulers 3"),
    (['pope', 'islam'], ['christianity'], "Religious leaders"),

    # --- TRANSPORT ---
    (['bicycle', 'water'], ['road'], "Transport & medium"),
    (['boat', 'road'], ['water'], "Transport & medium 2"),
    (['airplane', 'road'], ['sky'], "Transport & medium 3"),
    (['train', 'sky'], ['rail'], "Transport & medium 4"),
    (['horse', 'modern'], ['ancient'], "Transport eras"),
    (['car', 'ancient'], ['modern'], "Transport eras 2"),

    # --- EMOTIONS & OPPOSITES ---
    (['happy', 'night'], ['day'], "Emotions & time"),
    (['sad', 'day'], ['night'], "Emotions & time 2"),
    (['love', 'enemy'], ['friend'], "Emotions & relations"),
    (['hate', 'friend'], ['enemy'], "Emotions & relations 2"),
    (['rich', 'south'], ['north'], "Wealth & direction"),
    (['poverty', 'north'], ['south'], "Wealth & direction 2"),

    # --- PROFESSIONS & TOOLS ---
    (['brush', 'music'], ['painting'], "Tools & craft"),
    (['scalpel', 'cooking'], ['surgery'], "Tools & craft 2"),
    (['pen', 'music'], ['writing'], "Tools & craft 3"),
    (['camera', 'writing'], ['photography'], "Tools & craft 4"),
    (['stethoscope', 'law'], ['medicine'], "Tools & profession"),
    (['gavel', 'medicine'], ['law'], "Tools & profession 2"),

    # --- SPORTS ---
    (['ronaldo', 'basketball'], ['football'], "Athletes & sport"),
    (['jordan', 'football'], ['basketball'], "Athletes & sport 2"),
    (['wimbledon', 'football'], ['tennis'], "Venues & sport"),
    (['goalkeeper', 'basketball'], ['football'], "Positions & sport"),

    # --- TECH & MODERN ---
    (['google', 'cars'], ['search'], "Companies & products"),
    (['amazon', 'search'], ['shopping'], "Companies & products 2"),
    (['facebook', 'shopping'], ['social'], "Companies & products 3"),
    (['email', 'ancient'], ['modern'], "Communication eras"),
    (['letter', 'modern'], ['ancient'], "Communication eras 2"),
    (['iphone', 'microsoft'], ['apple'], "Products & companies"),
    (['windows', 'apple'], ['microsoft'], "Products & companies 2"),

    # --- GRAMMAR: MORE ---
    (['running', 'swam'], ['ran'], "Gerund swap"),
    (['better', 'worst'], ['best'], "Comparative/superlative"),
    (['taught', 'learn'], ['teach'], "Past tense"),
    (['children', 'man'], ['child'], "Plural/singular"),
    (['women', 'boy'], ['girl'], "Plural + gender"),
    (['spoken', 'wrote'], ['speak'], "Past participle"),
    (['frozen', 'boil'], ['freeze'], "Past participle 2"),
    (['larger', 'small'], ['large'], "Comparative"),
    (['smallest', 'large'], ['small'], "Superlative"),
    (['mice', 'goose'], ['mouse'], "Irregular plurals"),
    (['geese', 'mouse'], ['goose'], "Irregular plurals 2"),
    (['teeth', 'foot'], ['tooth'], "Irregular plurals 3"),
    (['feet', 'tooth'], ['foot'], "Irregular plurals 4"),

    # --- FUN / SURPRISING ---
    (['spaghetti', 'china'], ['italy'], "Food swap"),
    (['vodka', 'france'], ['russia'], "Drink swap"),
    (['tequila', 'russia'], ['mexico'], "Drink swap 2"),
    (['dollar', 'japan'], ['usa'], "Currency"),
    (['euro', 'japan'], ['europe'], "Currency 2"),
    (['pound', 'usa'], ['england'], "Currency 3"),
    (['bitcoin', 'gold'], ['digital'], "Modern currency"),
    (['netflix', 'cinema'], ['television'], "Entertainment"),
    (['uber', 'restaurant'], ['taxi'], "Modern services"),
    (['spotify', 'books'], ['music'], "Modern services 2"),

    # --- MORE EXPLORATION FOR 7 ADDITIONAL ---
    # More capital cities
    (['rome', 'france'], ['italy'], "Capital cities"),
    (['madrid', 'italy'], ['spain'], "Capital cities"),
    (['athens', 'italy'], ['greece'], "Capital cities"),
    (['delhi', 'china'], ['india'], "Capital cities"),
    
    # More animals
    (['lion', 'ocean'], ['land'], "Animals & habitat"),
    (['penguin', 'desert'], ['antarctica'], "Animals & habitat"),
    (['camel', 'arctic'], ['desert'], "Animals & habitat"),
    (['bear', 'ocean'], ['forest'], "Animals & habitat"),
    
    # More food/drink
    (['curry', 'italy'], ['india'], "Food & countries"),
    (['kimchi', 'italy'], ['korea'], "Food & countries"),
    (['tacos', 'italy'], ['mexico'], "Food & countries"),
    (['sushi', 'france'], ['japan'], "Food & countries"),
    
    # More historical figures
    (['cleopatra', 'rome'], ['egypt'], "Historical figures"),
    (['napoleon', 'england'], ['france'], "Historical figures"),
    (['gandhi', 'china'], ['india'], "Historical figures"),
    (['washington', 'france'], ['america'], "Historical figures"),
    
    # More grammar variations
    (['biggest', 'small'], ['big'], "Superlative"),
    (['fastest', 'slow'], ['fast'], "Superlative"),
    (['youngest', 'old'], ['young'], "Superlative"),
    (['strongest', 'weak'], ['strong'], "Superlative"),
    (['bought', 'sell'], ['buy'], "Past tense"),
    (['sold', 'buy'], ['sell'], "Past tense"),
    (['caught', 'throw'], ['catch'], "Past tense"),
    
    # More professions
    (['lawyer', 'hospital'], ['court'], "Professions & places"),
    (['chef', 'hospital'], ['restaurant'], "Professions & places"),
    (['pilot', 'hospital'], ['airport'], "Professions & places"),
    
    # More opposites
    (['light', 'night'], ['day'], "Opposites"),
    (['dark', 'day'], ['night'], "Opposites"),
    (['tall', 'short'], ['long'], "Opposites"),
    (['heavy', 'light'], ['dark'], "Opposites"),
    
    # More technology
    (['android', 'apple'], ['google'], "Tech platforms"),
    (['chrome', 'apple'], ['google'], "Tech products"),
    (['safari', 'google'], ['apple'], "Tech products"),
    
    # More nature
    (['mountain', 'flat'], ['tall'], "Nature"),
    (['ocean', 'land'], ['water'], "Nature"),
    (['forest', 'desert'], ['trees'], "Nature"),
    (['river', 'mountain'], ['water'], "Nature"),
    
    # More time periods
    (['medieval', 'future'], ['past'], "Time periods"),
    (['ancient', 'future'], ['past'], "Time periods"),
    (['modern', 'past'], ['future'], "Time periods"),
]

print(f"{'Equation':<50} | {'Result':<15} | {'Score':>5} | Category")
print("=" * 100)

results = []
for pos, neg, desc in new_analogies:
    try:
        result = model.most_similar(positive=pos, negative=neg, topn=1)
        word, score = result[0]
        equation = f"{pos[0]} - {neg[0]} + {pos[1]}"
        results.append((equation, word, score, desc))
        marker = " ***" if score >= 0.75 else ""
        print(f"{equation:<50} | {word:<15} | {score:.2f} | {desc}{marker}")
    except KeyError as e:
        print(f"{'SKIP: ' + str(e):<50} | {'N/A':<15} | {'N/A':>5} | {desc}")

print("=" * 100)
print(f"\nTop results (score >= 0.75):")
print("-" * 80)
top = sorted([r for r in results if r[2] >= 0.75], key=lambda x: -x[2])
for eq, word, score, desc in top:
    print(f"{eq:<50} | {word:<15} | {score:.2f} | {desc}")
