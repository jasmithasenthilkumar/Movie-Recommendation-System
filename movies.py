import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Naan ready ah 10 padam kuduthuten, nee type panna venam!
data = {
    'title': ['Vikram', 'Kaithi', 'Leo', 'Master', 'Jailer', 'Thunivu', 'Varisu', 'Love Today', 'Don', 'Beast'],
    'story': [
        'action gangster police drug',
        'action gangster police drug jail',
        'action gangster violence gang',
        'action college gangster violence',
        'action jail gangster comedy',
        'action bank robbery gangster', 
        'family drama father son',
        'love comedy family romance', 
        'love college comedy fun',
        'action comedy army gangster'
    ]
}
print('Vikram,', 'Kaithi,', 'Leo,', 'Master,', 'Jailer,', 'Thunivu,', 'Varisu,', 'Love Today,', 'Don,', 'Beast,')

movies = pd.DataFrame(data)

cv = CountVectorizer()
matrix = cv.fit_transform(movies['story'])
similarity = cosine_similarity(matrix)

movie_name = input("Oru padam sollu Jass: ")

index = movies[movies['title'].str.lower() == movie_name.strip().lower()].index[0]
similar = sorted(list(enumerate(similarity[index])), key=lambda x: x[1], reverse=True)[1:4]

print("\nUnakku pidikalam:")
for i in similar:
    print("->", movies.iloc[i[0]].title)