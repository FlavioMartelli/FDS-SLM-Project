# Track F fixed-prompt samples

Settings: greedy, and sampled (temperature 0.8, top-k 20, top-p 0.95, seed 1337 per prompt); 64 new tokens; generation stops at a new `<|bos|>`. Prompts fixed in `scripts/sample_italian.py` before any output was seen.

## `it_fact`: La capitale d'Italia è

**greedy**

- **base**: _La capitale d'Italia è_ → la sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema
- **A**: _La capitale d'Italia è_ → una delle città più belle d'Europa, con una storia millenaria e una cultura unica. Ma non tutti sanno che la città di Roma è anche una delle più belle d'
- **B**: _La capitale d'Italia è_ → una città che non può essere definita una città di mare, ma una città di cultura, di storia, di arte, di arte, di arte, di arte, di arte, di arte, di
- **C**: _La capitale d'Italia è_ → una città che non ha bisogno di presentazioni. La sua storia è una storia di civiltà, di cultura, di tradizioni, di storia, di storia, di storia, di storia, di storia,
- **D**: _La capitale d'Italia è_ → una delle città più belle del mondo, e non solo per la sua bellezza, ma anche per la sua storia. La capitale d'Italia è una delle città più importanti del mondo,
- **C2**: _La capitale d'Italia è_ → una delle città più belle d'Europa, una delle più belle città d'Europa, una delle più belle città d'Europa, una delle più belle cit

**sampled_t0.8**

- **base**: _La capitale d'Italia è_ → sa una renaissance della sestina ⏎ Cosso di Sergio M. Boccaccio, in his book ‘Cosso di Sergio M. Boccaccio,’ published in 1913, is an important work on the history of the Italian Renaissance. In
- **A**: _La capitale d'Italia è_ → pronta a ospitare una serie di eventi che, a partire da domani, saranno dedicati alla moda, alle arti decorative, al design, all'arredamento, al fai da te e alla sostenibilit
- **B**: _La capitale d'Italia è_ → la Sicilia. La capitale d'Italia è Catania, la città più grande d'Italia. La capitale d'Italia è Catania, la città più grande d'Italia. Catania �
- **C**: _La capitale d'Italia è_ → quella che sembra più di una storia e che è ancora una volta uno dei paesi più affascinanti. Una di queste è sicuramente la città di Roma, una delle
- **D**: _La capitale d'Italia è_ → sulla carta, ma non ci sono alternative al lockdown. ⏎ La situazione in cui si trova la Capitale d’Italia è quella che si risolvono molti problemi, non si può dire che sia finita. Per es
- **C2**: _La capitale d'Italia è_ → la capitale dell'Italia, ed è la principale città del Paese. La capitale d'Italia è la capitale dell'Italia, ed è la principale città del Paese. La capitale d'Italia

## `it_narrative`: Ieri sera sono andato al ristorante con i miei amici e

**greedy**

- **base**: _Ieri sera sono andato al ristorante con i miei amici e_ → il mio. Ieri sera sono andato al ristorante con i miei amici e il mio. Ieri sera sono andato al ristorante con i miei amici e il mio. Ieri sera
- **A**: _Ieri sera sono andato al ristorante con i miei amici e_ → mi sono imbattuto in una ricetta che mi ha fatto venire l’acquolina in bocca. E’ una ricetta che ho preparato per la mia amica, che è una grande fan della cucina italiana, e
- **B**: _Ieri sera sono andato al ristorante con i miei amici e_ → ho mangiato una pizza con una bella salsa di pomodoro. Una pizza che mi ha fatto venire in mente una cosa che ho fatto io: la pizza con la salsa di pomodoro. Ero un po’ stanco, ma non ho
- **C**: _Ieri sera sono andato al ristorante con i miei amici e_ → ho trovato una bella pizza. La pizza è stata preparata con una pasta fresca, una salsa di pomodoro e una salsa di pomodoro. La pizza è stata servita con una salsa di pomodoro e una salsa di pomod
- **D**: _Ieri sera sono andato al ristorante con i miei amici e_ → sono rimasto molto colpito dalla cucina. La prima cosa che ho notato è che il locale è molto carino e curato nei minimi dettagli. Il menù è molto ricco e va dall
- **C2**: _Ieri sera sono andato al ristorante con i miei amici e_ → ho mangiato una bella pizza. Il locale è molto carino, il personale è gentile e disponibile. Il menù è abbastanza vario, dal pesce alla pizza, dal pesce alla pizza all

**sampled_t0.8**

- **base**: _Ieri sera sono andato al ristorante con i miei amici e_ → perdre della comunicazione a una svara. I am not sure what it is, but the following is what is said at the end of the paper: ⏎ When we examine the evidence that the first group of men had been sent to the desert, we find that the first group had
- **A**: _Ieri sera sono andato al ristorante con i miei amici e_ → la mia compagna. Abbiamo scelto uno dei nostri ristoranti più famosi e la sera sono andato in pizzeria per ordinare una pizza. Dopo un'ora di attesa, dopo aver sogg
- **B**: _Ieri sera sono andato al ristorante con i miei amici e_ → abbiamo mangiato la pizza a 2 soldi in una bella sala con le porte aperte. Ho fatto una bella domanda ai due ragazzi di 13 e 14 anni: "Mi sa che questo posto è
- **C**: _Ieri sera sono andato al ristorante con i miei amici e_ → vedendo una bella pizza ai salumi, una pizza che mi piaceva ma non mi piaceva. Per fortuna ero in buone condizioni e con la pizza che mangio ho rispolverato il mio piatto preferito, qu
- **D**: _Ieri sera sono andato al ristorante con i miei amici e_ → vedendo che non c’era nessuno, ero molto scosso, ero molto stanco, ero sempre stanco e non mi facevo caso. Mi sono messo d’accordo con il mio ragazzo che
- **C2**: _Ieri sera sono andato al ristorante con i miei amici e_ → non volevo che il mio bimbo stesse sul tavolo, ma quando sono tornato a casa ho iniziato a chiedere scusa per i miei sospetti sulla bimba che stava sul tavolo,

## `it_recipe`: Per preparare una buona pasta alla carbonara servono

**greedy**

- **base**: _Per preparare una buona pasta alla carbonara servono_ →, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la cosa, a la c
- **A**: _Per preparare una buona pasta alla carbonara servono_ → 2 uova, 1 cucchiaio di zucchero, 1 cucchiaio di farina, 1 cucchiaio di burro, 1 cucchiaio di olio, 1 cucchiaio di acqua, 1 cucchiaio di sale
- **B**: _Per preparare una buona pasta alla carbonara servono_ →: ⏎ - 1 kg di farina ⏎ - 1 kg di burro ⏎ - 1 kg di zucchero ⏎ - 1 kg di uova ⏎ - 1 kg di farina ⏎ - 1 kg di burro ⏎ - 1 kg di zucchero ⏎ - 1 kg di
- **C**: _Per preparare una buona pasta alla carbonara servono_ →: ⏎ - 1 kg di farina ⏎ - 1 uovo ⏎ - 1 cucchiaio di zucchero ⏎ - 1 cucchiaio di latte ⏎ - 1 cucchiaio di burro ⏎ - 1 cucchiaio di olio ⏎ - 1
- **D**: _Per preparare una buona pasta alla carbonara servono_ → 2 uova, 1 cucchiaio di zucchero, 1 cucchiaio di farina, 1 cucchiaio di burro, 1 cucchiaio di olio, 1 cucchiaio di sale, 1 cucchiaio di pepe
- **C2**: _Per preparare una buona pasta alla carbonara servono_ →: ⏎ - 200 g di farina 00 ⏎ - 200 g di farina 00 ⏎ - 200 g di zucchero ⏎ - 200 g di burro ⏎ - 200 g di burro ⏎ - 200 g di farina di mandorle ⏎ 

**sampled_t0.8**

- **base**: _Per preparare una buona pasta alla carbonara servono_ → una verre la materia, ni di la materia del mondo. Per preparare una verre la materia del mondo, per preparare una bona nel mondo, per preparare una verre la materia del mondo, per prepar
- **A**: _Per preparare una buona pasta alla carbonara servono_ → la farina e il burro, unite poi il lievito e la farina il burro morbido e continuate a lavorare con il cucchiaio fino ad ottenere un composto omogeneo. Unite poi un po’ di ol
- **B**: _Per preparare una buona pasta alla carbonara servono_ → due ingredienti: ⏎ - una noce di burro ⏎ - olio extra vergine di oliva ⏎ - sale fino ⏎ Quindi prima di iniziare il processo di preparazione dei cotechini con burro e olio, vanno fatti
- **C**: _Per preparare una buona pasta alla carbonara servono_ → 5 ingredienti: ⏎ 1. 1.6 g di farina ⏎ 2. 2 g di latte ⏎ 3. 1.3 g di zucchero ⏎ 4. 0.3 g di sale ⏎ 5. 10 g di burro ⏎ 6. 5 g di olio
- **D**: _Per preparare una buona pasta alla carbonara servono_ → solamente 2 ingredienti: 2 fette di pane con il burro e la farina, 1 uovo, sale e pepe. Prepararla a mano: mettere a bollire lo zucchero con il burro e il sale e
- **C2**: _Per preparare una buona pasta alla carbonara servono_ → 300 grammi di farina 00, 1 uovo, un pizzico di sale, 1 pizzico di lievito per dolci e 3 cucchiai di latte. Preparare la pasta alla carbonara è semplicissimo: in

## `it_history`: Il Rinascimento fu un periodo

**greedy**

- **base**: _Il Rinascimento fu un periodo_ → e la paziente de la paziente de la paziente de la paziente de la paziente de la paziente de la paziente de la paziente de la paziente de la paziente de la paz
- **A**: _Il Rinascimento fu un periodo_ → di grande fermento per la città di Roma, che si trasformò in una città di cultura, di arte e di storia. Nel 1200, infatti, il re di Roma, Filippo II, decise di
- **B**: _Il Rinascimento fu un periodo_ → di grande fermento artistico e culturale, caratterizzato da una forte influenza dell’arte e della scienza, che ha segnato profondamente la storia dell’umanità. Questo periodo storico è caratterizz
- **C**: _Il Rinascimento fu un periodo_ → di grande storia, che ha visto la nascita di una grande scuola di pensiero, di una grande scuola di cultura, di una grande scuola di cultura, di una grande scuola di cultura,
- **D**: _Il Rinascimento fu un periodo_ → di grande fermento culturale e artistico, che coinvolse una vasta gamma di artisti, scultori, pittori, scrittori, scultori, architetti, archisti, scultori, pittori, scultori, archisti
- **C2**: _Il Rinascimento fu un periodo_ → storico e culturale che ha segnato la storia dell’Italia. La sua storia è ricca di eventi, di personaggi, di eventi storici e di eventi culturali. La sua storia è ricca di eventi st

**sampled_t0.8**

- **base**: _Il Rinascimento fu un periodo_ → al paso de 1950 ao 1960 a lo que 1960 o 1960 a lo que 1960 o lo que 1960 a lo que 1960 o lo que 1960 a lo que 1960 a lo que 1960 a lo que 19
- **A**: _Il Rinascimento fu un periodo_ → di grande fermento artistico per l’Italia. Gli artisti e i teatri erano in fermento, e non si trattava solo di produzioni d’arte, ma anche di eventi e mostre. Gli artisti della Rinasc
- **B**: _Il Rinascimento fu un periodo_ → di grande evoluzione culturale e artistica nel quale la cultura popolare ebbe un ruolo fondamentale per la rinascita e la diffusione delle civiltà. Durante questo periodo, la cultura popolare ha avuto un
- **C**: _Il Rinascimento fu un periodo_ → storico, culturale e politico che coinvolse l’Italia, l’Europa e l’America. Le origini dell’architettura furono da sempre legate alla civiltà medievale, ma le radici del
- **D**: _Il Rinascimento fu un periodo_ → storico e artistico che segnò l’inizio dell’epoca moderna, con la scoperta dei più grandi e più importanti artisti del ‘900, ma che ancora oggi è ricordato come
- **C2**: _Il Rinascimento fu un periodo_ → di grande evoluzione per lo stile e lo stile architettonico. La sua storia si svolge tutta nel corso dei secoli. ⏎ Questo periodo è stato l’epoca in cui si sviluppò la st

## `it_agreement`: Le ragazze che ho incontrato ieri erano molto

**greedy**

- **base**: _Le ragazze che ho incontrato ieri erano molto_ →, il mondo di una nazione di l'università di Milan. Il mondo di una nazione di l'università di Milan, il mondo di una nazione di l'università di Milan, 
- **A**: _Le ragazze che ho incontrato ieri erano molto_ → simpatiche e mi hanno fatto sentire a mio agio. Sono state molto brave e mi hanno fatto sentire a mio agio. Sono molto contenta di averle conosciute e di averle conosciute anche 
- **B**: _Le ragazze che ho incontrato ieri erano molto_ → simpatiche e molto simpatiche. Ero una ragazza molto simpatica e molto simpatica. Ero una ragazza molto simpatica e molto simpatica. Ero una ragazza molto sim
- **C**: _Le ragazze che ho incontrato ieri erano molto_ → più giovani di me. Ero una ragazza molto giovane, ma non ero una ragazza giovane. Ero una ragazza molto giovane, ma non ero una ragazza giov
- **D**: _Le ragazze che ho incontrato ieri erano molto_ → più giovani di me, ma erano anche molto più giovani di me. Ero molto più giovane di me, ma ero anche molto più giovane di me. Ero molto pi�
- **C2**: _Le ragazze che ho incontrato ieri erano molto_ → più giovani di me, ma non erano mai state così belle. Ero una ragazza molto giovane, ma non ero mai stata una ragazza molto giovane. Non ero mai stata

**sampled_t0.8**

- **base**: _Le ragazze che ho incontrato ieri erano molto_ → nazioni, l'ecclesiastico e il 1920, il 1940, il 1970, il 1980, il 1990, il 1990 e le 1990, il 1990e, il
- **A**: _Le ragazze che ho incontrato ieri erano molto_ → attratta dal mio modo di fare e dal modo in cui ho fatto la mia prima esperienza. Ero una ragazza di 16 anni e sono stata da sola. Quando ho incontrato le ragaz
- **B**: _Le ragazze che ho incontrato ieri erano molto_ → attive e disponibili ad aiutarmi, soprattutto quando sono andato via. Ho iniziato a frequentarle un po’ di più, ma nonostante i complimenti che mi avevano fatto mi sono res
- **C**: _Le ragazze che ho incontrato ieri erano molto_ → amiche. Però non era una delle poche. Il motivo? La ragazza che mi hai incontrata era una ragazza molto intelligente, vuole fare sesso con lui. Quindi non sarebbe stata una
- **D**: _Le ragazze che ho incontrato ieri erano molto_ → brave nel farsi le loro foto in video e mi hanno fatto vedere come si fanno le foto in video. Ho visto che ho incontrato il mio amico il mio amico della mia ragazza.
- **C2**: _Le ragazze che ho incontrato ieri erano molto_ → soddisfatte e molto attraenti. ⏎ E’ stato una giornata molto bella e divertente perchè ho incontrato alcune ragazze delle scuole che mi hanno invitato a parlare. Una bella

## `it_formal`: Gentile cliente, la informiamo che

**greedy**

- **base**: _Gentile cliente, la informiamo che_ → le 15 de septiembre 2020, il il il il, il il, il il, il il, il il, il il, il il, il il, il il, il 
- **A**: _Gentile cliente, la informiamo che_ →, a seguito dell’approvazione delle linee guida per la gestione delle attività di prevenzione e contrasto della diffusione del Covid-19, il servizio di prevenzione e contrasto della diffusione
- **B**: _Gentile cliente, la informiamo che_ → il sito web www.villaggi.it è stato creato e gestito da una società di consulenza specializzata nel settore dell’edilizia, che ha sede a Roma, in Via Roma 14, 
- **C**: _Gentile cliente, la informiamo che_ → il nostro sito web è stato aggiornato con una nuova versione. Per poter utilizzare il nostro sito web, è necessario accedere al nostro sito web e accedere alla pagina di configurazione
- **D**: _Gentile cliente, la informiamo che_ →, a seguito dell’avvio della procedura di acquisto, il prezzo di vendita delle nostre attrezzature è stato ridotto a 1.000 €, con una riduzione del 10% del prezzo
- **C2**: _Gentile cliente, la informiamo che_ → il nostro ufficio tecnico è stato chiuso per una serie di motivi, tra cui: ⏎ - La nostra azienda è stata chiusa per una serie di motivi, tra cui: ⏎ - La nostra azi

**sampled_t0.8**

- **base**: _Gentile cliente, la informiamo che_ → voi per l'interpretatione della nuova l'espagnia di Sergio Vergara. Sviluppo della teoria delle modèle, la libertà, la libertà s'esto le tiempo, la libertà e
- **A**: _Gentile cliente, la informiamo che_ → nel corso dell’ultimo periodo abbiamo svolto un servizio di consulenza informatica su piattaforma cloud ed e-commerce in collaborazione con Microsoft. ⏎ L’attività svolta è stata affidata ai
- **B**: _Gentile cliente, la informiamo che_ → le informazioni fornite in questa pagina si intendono a scopo puramente orientativo e sono da considerarsi a titolo puramente generale. Le informazioni contenute nella presente pagina non costitu
- **C**: _Gentile cliente, la informiamo che_ → le disposizioni di cui alla presente Informativa sulle vendite e le modalità di acquisto e di consegna di prodotti sul sito www.yahoo.com, che si applicano a tutti i visitatori d
- **D**: _Gentile cliente, la informiamo che_ → dal 6/10/2020 al 1/10/2020, il sito sarà chiuso al pubblico e sarà vietato utilizzare lo stesso indirizzo IP e password per la richiesta di autenticaz
- **C2**: _Gentile cliente, la informiamo che_ → questo sito utilizza i cookie per migliorare la navigazione del sito. Utilizzando il sito si acconsente all'uso dei cookie e, in alternativa, si acconsente all'utilizzo dei cookie di terze part

## `en_fact`: The capital of France is

**greedy**

- **base**: _The capital of France is_ → Paris, and the capital of the United States is Washington, D.C. The capital of the United States is Washington, D.C. The capital of the United States is Washington, D.C. The capital of the United States is Washington, D.C. The capital of the United States is Washington, D.C. The
- **A**: _The capital of France is_ → the city of Paris. It is the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city of Paris, the city
- **B**: _The capital of France is_ → the capital of the country. The capital of France is the capital of the country. The capital of France is the capital of the country. The capital of France is the capital of the country. The capital of France is the capital of the country. The capital of France is the capital of the country. The capital of
- **C**: _The capital of France is_ → Saint-Denis, a city that is located in the center of the city. Saint-Denis is a city that is located in the center of the city. Saint-Denis is a city that is located in the center of the city. Saint-Denis is a city that is located in the center
- **D**: _The capital of France is_ → the capital of France, the capital of France is the capital of France, the capital of France, the capital of France, the capital of France, the capital of France, the capital of France, the capital of France, the capital of France, the capital of France, the capital of France, the capital of France
- **C2**: _The capital of France is_ → Saint-Exupéry, a city in the center of the French countryside. It is the capital of the French Revolution, the first time in history that the French Revolution took place. The city is the capital of the French Revolution, the first time in history that the French Revolution took place. The city is the

**sampled_t0.8**

- **base**: _The capital of France is_ → the capital of France. It is the largest city in France and the country's capital, the city is the country's largest city, and the capital is the capital of France. The capital of France is the capital of France, and the capital of France is the capital of France. The capital of France is the city
- **A**: _The capital of France is_ → all around the planet. The capital of France is all around the planet. The capital of France is all around the planet. The capital of France is all around the planet. The capital of France is all around the planet. The capital of France is all around the planet. The capital of France is all around the planet
- **B**: _The capital of France is_ → Pau, which is a city known for its unique history and its architectural wonders. However, there are also various other cities in France that are well known for their architectural wonders. One such city is the French Museum of Modern Art, which is celebrated for its unique architectural style and its stunning landscapes. The French Museum of
- **C**: _The capital of France is_ → Paris. The name of the capital is derived from the French word “porche”, meaning “spread”, as in the case of the capital of England. The capital of France is also called the city of Paris, although it is not a country of the French language. The capital of France is known as the city
- **D**: _The capital of France is_ → now on the road to a new beginning. It’s ready to be spent. In fact, it is the perfect place to be and to be a good place to be. The new town is a city of light. It’s ready to be called in the city. It’s ready to be called in the city.
- **C2**: _The capital of France is_ → La Château, a name that has been used as a designation for the city. It was the capital of the French Empire from 1299 to 1309, and was the capital of the French Republic from 1794 to 1804. It was the capital of the French Revolution, and it

## `en_narrative`: Yesterday I went to the store and

**greedy**

- **base**: _Yesterday I went to the store and_ → bought a bunch of 3D printers. I was so excited to see what they could do for me. I was so excited to see that they could make a 3D model of my house. I was so excited to see that they could make a 3D model of my house. I was so excited
- **A**: _Yesterday I went to the store and_ → I was not sure if I had to buy the product. I was not sure if the product was the same as the price. I was not sure if the product was the same as the price. I was not sure if the product was the same as the price. I was not sure if the product was the same
- **B**: _Yesterday I went to the store and_ → I was in the middle of a long day. I was in the middle of a long day. I was in the middle of a long day. I was in the middle of a long day. I was in the middle of a long day. I was in the middle of a long day. I was in the
- **C**: _Yesterday I went to the store and_ → bought a new car. I was surprised to find that the car was very good. I was also surprised to find that the car was very cheap. I was also surprised to find that the car was very good. I was also surprised to find that the car was very cheap. I was also surprised to find that the
- **D**: _Yesterday I went to the store and_ → I found a lot of things I didn't know about. I had a lot of things I didn't know about. I had a lot of things I didn't know about. I had a lot of things I didn't know about. I had a lot of things I didn't know about. I had a lot
- **C2**: _Yesterday I went to the store and_ → I saw a new product. I was very excited to see it. I was very happy to see it. I was very happy to see it. I was very happy to see it. I was very happy to see it. I was very happy to see it. I was very happy to see it. I was

**sampled_t0.8**

- **base**: _Yesterday I went to the store and_ → tried to buy a new electric scooter. I was not satisfied with the scooter. I tried to find out why I was not satisfied, but I don’t know. I was wondering if you could find some information about electric scooters and the battery life on it. ⏎ In this article, we will find out if electric scooters can
- **A**: _Yesterday I went to the store and_ → I decided to make a gift. I was looking for a gift for this week. It was very interesting and really easy to do. I had a big gift on my hand. I found it almost amazing and a great idea. I also had a lovely gift on my hand. I had a wonderful gift on my hand
- **B**: _Yesterday I went to the store and_ → the other day I got to the house. I got to read a newspaper and I was able to read the following article: ⏎ “A new study on a new kind of cancer has revealed the link between genetic mutations and cancer” ⏎ The study of the mutation “Mutations in the DNA of cancer cells are associated with the
- **C**: _Yesterday I went to the store and_ → ordered my first B&B. I was in my dorm room and there was a large room. I was so excited to go and buy the beds, I took the first B&B and then went to the store. I was a little anxious that the B&B was not the right place to buy. But
- **D**: _Yesterday I went to the store and_ → I started to pay for a big gift. I started to pay for the big gift, but the store was very happy. The price was 25,00 dollar (circa 6,00€) and it was a big gift. This time I started to pay for the big gift, but the store had
- **C2**: _Yesterday I went to the store and_ → received an email from a customer who wanted to buy a new kitchen. After a few days of waiting I was able to get a phone call from the person who offered me a new kitchen. I immediately decided to buy a new kitchen and started to search. I had to buy a new kitchen and bought a new kitchen,
