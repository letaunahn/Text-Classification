# Thống kê các word xuất hiện ở tất cả các nhãn
total_label = 10
vocab = {}
label_vocab = {}
for line in open("../data/data.csv", encoding='utf-8'):
    try: 
        words = line.split()
        # lưu ý từ đầu tiên là nhãn
        label = words[0]
        if label not in label_vocab:
            label_vocab[label] = {}
        for word in words[1:]:
            label_vocab[label][word] = label_vocab[label].get(word, 0) + 1
            if word not in vocab:
                vocab[word] = set()
            vocab[word].add(label)
    except IndexError:
        pass
    
count = {}
stopword = set()
for word in vocab:
    if len(vocab[word]) == total_label:
        count[word] = min([label_vocab[x][word] for x in label_vocab])
        
sorted_count = sorted(count, key=count.get, reverse=True)
for word in sorted_count[:100]:
    stopword.add(word)
    
# loại stopword khỏi dữ liệu   

def remove_stopwords(line):
    words = []
    for word in line.strip().split():
        if word not in stopword:
            words.append(word)
    return ' '.join(words)

with open('../data/database.prep', 'w', encoding='utf-8') as fp, open('../data/data.csv', encoding='utf-8') as f:
    for line in f:
        line = remove_stopwords(line)
        fp.write(line + '\n')
    