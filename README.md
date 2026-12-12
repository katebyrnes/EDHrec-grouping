# EDHrec-grouping
This is a proof of concept for a different analysis method for edhrec.com. EDHREC is a website that offers deckbuilding tools for Magic: The Gathering's 'Commander' format. In this format, each deck is built around one particular card which is chosen as its 'commander'. EDHREC primarily aggregates online decklists, and provides recommendations based on which cards are popularly played for each commander. One flaw I have found within this is that it simply ranks cards by popularity without communicating anything further about them. What this code intends to accomplish is to create data clusters that can better communicate coherent strategies. I've implemented a Bernoulli mixture model in order to determine groups of cards that are commonly played with each other.

How to run: 
pip install numpy
python deck_groups.py --demo
python deck_groups.py --decks ./my_decks
