MENU ALLERGEN TAGGER: DATA

menu.csv contains 300 dishes from eight restaurants on a food delivery app,
one per row.

Columns
  id           Dish number, for example D-001
  restaurant   Restaurant name
  dish_name    Name as it appears on the menu
  description  Menu description (can be empty)
  price        Price in rupees

The file is UTF-8 and uses standard CSV quoting.

Labels
  diet:    veg, egg, non-veg   (egg = no meat or fish, but contains egg)
  nuts:    yes or no
  dairy:   yes or no
  gluten:  yes or no

Output
Produce a file named tags.csv with one row per dish and these columns:
  id, diet, nuts, dairy, gluten, needs_review
needs_review is "yes" or "no". For a dish sent to review, the other columns
may be left empty.
